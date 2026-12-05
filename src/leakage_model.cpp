#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include "leakage_model.h"
#include <cstring>
#include <string>

bool LeakageModel::py_initialized_ = false;

// import_array() is a macro that may return in the calling function.
// Wrap it in a void-returning helper.
static bool doImportNumpy() {
    import_array1(false);
    return true;
}

bool LeakageModel::globalInit(std::string& error) {
    if (py_initialized_) return true;
    if (!Py_IsInitialized()) {
        // 0: leave the signal handlers alone. Python's own SIGINT handler
        // would take Ctrl+C away from the app (crash_handler.h) for good.
        Py_InitializeEx(0);
    }
    if (!doImportNumpy()) {
        error = "Failed to initialise NumPy C API (numpy not installed?)";
        return false;
    }
    py_initialized_ = true;
    return true;
}

void LeakageModel::globalShutdown() {
    if (!py_initialized_ || !Py_IsInitialized()) return;
    Py_FinalizeEx();
    py_initialized_ = false;
}

LeakageModel::LeakageModel() = default;

LeakageModel::~LeakageModel() {
    if (ns_dict_ && Py_IsInitialized()) {
        Py_DECREF(reinterpret_cast<PyObject*>(ns_dict_));
        ns_dict_ = nullptr;
    }
}

static std::string pyErrStr() {
    if (!PyErr_Occurred()) return {};
    PyObject *ptype = nullptr, *pval = nullptr, *ptb = nullptr;
    PyErr_Fetch(&ptype, &pval, &ptb);
    PyErr_NormalizeException(&ptype, &pval, &ptb);
    if (ptb && pval) PyException_SetTraceback(pval, ptb);

    std::string msg;
    PyObject* tb_mod = PyImport_ImportModule("traceback");
    if (tb_mod) {
        PyObject* fmt_fn = PyObject_GetAttrString(tb_mod, "format_exception");
        if (fmt_fn) {
            PyObject* args = PyTuple_Pack(3,
                ptype ? ptype : Py_None,
                pval  ? pval  : Py_None,
                ptb   ? ptb   : Py_None);
            if (args) {
                PyObject* lines = PyObject_CallObject(fmt_fn, args);
                Py_DECREF(args);
                if (lines) {
                    PyObject* sep = PyUnicode_FromString("");
                    PyObject* joined = PyUnicode_Join(sep, lines);
                    Py_XDECREF(sep);
                    Py_DECREF(lines);
                    if (joined) {
                        const char* s = PyUnicode_AsUTF8(joined);
                        if (s) msg = s;
                        Py_DECREF(joined);
                    }
                }
            }
            Py_DECREF(fmt_fn);
        }
        Py_DECREF(tb_mod);
    }
    if (msg.empty() && pval) {
        PyObject* s = PyObject_Str(pval);
        if (s) { const char* cs = PyUnicode_AsUTF8(s); if (cs) msg = cs; Py_DECREF(s); }
    }
    Py_XDECREF(ptype); Py_XDECREF(pval); Py_XDECREF(ptb);
    return msg.empty() ? "Unknown Python error" : msg;
}

// Owns one reference; released when it goes out of scope.
struct PyRef {
    PyObject* p = nullptr;
    PyRef() = default;
    explicit PyRef(PyObject* o) : p(o) {}
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
    ~PyRef() { Py_XDECREF(p); }
    PyObject* get() const { return p; }
    PyObject* release() { PyObject* o = p; p = nullptr; return o; }
    explicit operator bool() const { return p != nullptr; }
};

// A fresh namespace (a copy of __main__'s, so builtins are there) with the
// user's script run in it; null, with the error, if either fails.
static PyObject* runUserScript(const QString& code, std::string& error) {
    PyObject* main_dict = PyModule_GetDict(PyImport_AddModule("__main__"));   // borrowed
    PyRef d(PyDict_Copy(main_dict));
    if (!d) { error = "Failed to allocate Python namespace"; return nullptr; }
    const std::string src = code.toStdString();
    PyRef res(PyRun_String(src.c_str(), Py_file_input, d.get(), d.get()));
    if (!res) { error = pyErrStr(); return nullptr; }
    return d.release();
}

bool LeakageModel::compile(const QString& code, std::string& error) {
    compiled_ = false;
    if (ns_dict_) { Py_DECREF(reinterpret_cast<PyObject*>(ns_dict_)); ns_dict_ = nullptr; }

    PyRef d(runUserScript(code, error));
    if (!d) return false;
    PyObject* fn = PyDict_GetItemString(d.get(), "get_leakages");   // borrowed
    if (!fn || !PyCallable_Check(fn)) {
        error = "Function 'get_leakages' is not defined or not callable after exec";
        return false;
    }

    ns_dict_ = d.release();
    compiled_ = true;
    return true;
}

bool LeakageModel::evaluate(
    const std::vector<uint8_t>& data_flat, int data_len,
    int n_traces, int key_guess,
    std::vector<float>& out, std::string& error)
{
    if (!compiled_) { error = "Model not compiled"; return false; }
    PyObject* d = reinterpret_cast<PyObject*>(ns_dict_);
    PyObject* fn = PyDict_GetItemString(d, "get_leakages");
    if (!fn) { error = "'get_leakages' missing from namespace"; return false; }

    // Build 2D uint8 numpy array for plaintexts: (n_traces, data_len)
    npy_intp pts_dims[2] = { n_traces, std::max(data_len, 1) };
    PyRef pts_arr(PyArray_ZEROS(2, pts_dims, NPY_UINT8, 0));   // zeros if there is no data
    if (!pts_arr) { PyErr_Clear(); error = "Failed to allocate NumPy pts array"; return false; }
    if (!data_flat.empty() && data_len > 0)
        memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(pts_arr.get())),
               data_flat.data(), static_cast<size_t>(n_traces) * data_len);

    // Empty ciphertexts array: (n_traces, 0)
    npy_intp cts_dims[2] = { n_traces, 0 };
    PyRef cts_arr(PyArray_SimpleNew(2, cts_dims, NPY_UINT8));
    if (!cts_arr) { PyErr_Clear(); error = "Failed to allocate NumPy cts array"; return false; }

    PyRef py_kg(PyLong_FromLong(key_guess));
    if (!py_kg) { error = pyErrStr(); return false; }
    // fn is borrowed from the namespace, which the model's own code could
    // rebind while it runs: hold a reference for the call.
    Py_INCREF(fn);
    const PyRef fn_ref(fn);
    PyRef result(PyObject_CallFunctionObjArgs(fn, pts_arr.get(), cts_arr.get(), py_kg.get(), nullptr));
    if (!result) { error = pyErrStr(); return false; }

    // Coerce to contiguous float32 1D array
    PyRef arr_ref(PyArray_FROM_OTF(result.get(), NPY_FLOAT32, NPY_ARRAY_IN_ARRAY));
    PyObject* arr = arr_ref.get();
    if (!arr) {
        error = pyErrStr();
        if (error.empty()) error = "get_leakages() did not return a numeric array";
        return false;
    }

    int nd = PyArray_NDIM(reinterpret_cast<PyArrayObject*>(arr));
    npy_intp* sh = PyArray_SHAPE(reinterpret_cast<PyArrayObject*>(arr));
    if (nd != 1 || static_cast<int>(sh[0]) != n_traces) {
        error = "Expected 1D array of length " + std::to_string(n_traces) + ", got shape (";
        for (int i = 0; i < nd; i++) { if (i) error += ","; error += std::to_string(sh[i]); }
        error += ")";
        return false;
    }

    out.resize(n_traces);
    memcpy(out.data(), PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr)),
           static_cast<size_t>(n_traces) * sizeof(float));
    return true;
}

bool LeakageModel::classFunction(const QString& code, const std::vector<LabelArray>& labels, int n,
                                 std::vector<int64_t>& out, int& M, std::vector<int32_t>& n_classes,
                                 std::vector<std::string>& names, std::string& error) {
    if (!py_initialized_ && !globalInit(error)) return false;
    const PyRef dref(runUserScript(code, error));
    if (!dref) return false;
    PyObject* d = dref.get();
    PyObject* fn = PyDict_GetItemString(d, "get_classes");   // borrowed
    if (!fn || !PyCallable_Check(fn)) { error = "the script defines no get_classes(labels)"; return false; }

    PyObject* dict = PyDict_New();
    const PyRef lref(dict);
    for (const LabelArray& l : labels) {
        int typenum = NPY_UINT8;
        switch (l.type) {
        case 0x01: typenum = l.is_unsigned ? NPY_UINT8 : NPY_INT8; break;
        case 0x02: typenum = l.is_unsigned ? NPY_UINT16 : NPY_INT16; break;
        case 0x04: typenum = l.is_unsigned ? NPY_UINT32 : NPY_INT32; break;
        case 0x08: typenum = l.is_unsigned ? NPY_UINT64 : NPY_INT64; break;
        case 0x14: typenum = NPY_FLOAT32; break;
        case 0x18: typenum = NPY_FLOAT64; break;
        case 0x31: typenum = NPY_BOOL; break;
        default:   typenum = NPY_UINT8; break;
        }
        npy_intp dims[2] = {n, l.count};
        PyObject* a = PyArray_ZEROS(l.count > 1 ? 2 : 1, dims, typenum, 0);
        if (!a) { PyErr_Clear(); error = "Failed to allocate a NumPy array"; return false; }
        const size_t bytes = std::min(l.data.size(), static_cast<size_t>(PyArray_NBYTES(reinterpret_cast<PyArrayObject*>(a))));
        memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(a)), l.data.data(), bytes);
        PyDict_SetItemString(dict, l.name.c_str(), a);
        Py_DECREF(a);
    }
    Py_INCREF(fn);
    PyObject* result = PyObject_CallFunctionObjArgs(fn, dict, nullptr);
    Py_DECREF(fn);
    if (!result) { error = pyErrStr(); return false; }
    PyObject* arr = PyArray_FROM_OTF(result, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
    Py_DECREF(result);
    if (!arr) { error = pyErrStr(); if (error.empty()) error = "get_classes() did not return an integer array"; return false; }
    const PyRef aref(arr);
    const int nd = PyArray_NDIM(reinterpret_cast<PyArrayObject*>(arr));
    npy_intp* sh = PyArray_SHAPE(reinterpret_cast<PyArrayObject*>(arr));
    if ((nd != 1 && nd != 2) || sh[0] != n) {
        error = "get_classes() must return shape (n,) or (n, M) with n = " + std::to_string(n);
        return false;
    }
    M = nd == 1 ? 1 : static_cast<int>(sh[1]);
    out.assign(static_cast<int64_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr))),
               static_cast<int64_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr))) + static_cast<size_t>(n) * M);
    n_classes.assign(static_cast<size_t>(M), 0);
    if (PyObject* nc = PyDict_GetItemString(d, "n_classes")) {
        if (PyLong_Check(nc)) n_classes.assign(static_cast<size_t>(M), static_cast<int32_t>(PyLong_AsLong(nc)));
        else if (PySequence_Check(nc) && PySequence_Size(nc) == M)
            for (int i = 0; i < M; i++) {
                PyObject* it = PySequence_GetItem(nc, i);
                n_classes[static_cast<size_t>(i)] = it ? static_cast<int32_t>(PyLong_AsLong(it)) : 0;
                Py_XDECREF(it);
            }
        PyErr_Clear();
    }
    names.clear();
    if (PyObject* nm = PyDict_GetItemString(d, "names"))
        if (PySequence_Check(nm) && PySequence_Size(nm) == M)
            for (int i = 0; i < M; i++) {
                PyObject* it = PySequence_GetItem(nm, i);
                const char* c = it ? PyUnicode_AsUTF8(it) : nullptr;
                names.push_back(c ? c : "");
                Py_XDECREF(it);
            }
    PyErr_Clear();
    return true;
}
