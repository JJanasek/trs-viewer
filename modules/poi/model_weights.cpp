#include "model_weights.h"

#include <algorithm>
#include <cmath>
#include <numeric>

bool modelWeights(const ta::ModelFile& m, ModelWeights& out, std::string& err) {
    out = ModelWeights();
    const size_t V = m.vars.size();
    if (m.templates.size() != V) {
        err = "the model's templates don't match its variables";
        return false;
    }
    int64_t last = -1;
    for (const ta::Template& t : m.templates)
        for (int32_t p : t.pois) last = std::max<int64_t>(last, p);
    const int64_t samples = static_cast<int64_t>(m.meta.value("samples").toDouble(0));
    out.L = samples > 0 ? samples : last + 1;
    if (out.L <= 0) {
        err = "the model has no points (no variable was fitted)";
        return false;
    }
    if (last >= out.L) {
        err = "the model's points lie outside its window (" + std::to_string(out.L) + " samples)";
        return false;
    }
    out.first_sample = static_cast<int64_t>(m.meta.value("first_sample").toDouble(0));
    out.keeps_positions = m.meta.contains("keeps_positions") ? m.meta.value("keeps_positions").toBool()
                                                             : m.meta.value("pipeline").toArray().isEmpty();
    out.reduce = m.meta.value("fit").toObject().value("reduce").toString().toStdString();
    out.names.resize(V);
    out.weight.assign(V, {});
    out.points.assign(V, {});
    out.dims.assign(V, 0);
    for (size_t v = 0; v < V; v++) {
        out.names[v] = m.vars[v].name;
        const ta::Template& t = m.templates[v];
        const bool fitted = v < m.fitted.size() ? m.fitted[v] != 0 : !t.pois.empty();
        if (!fitted || t.pois.empty()) continue;
        out.weight[v].assign(static_cast<size_t>(out.L), 0.0f);
        const auto P = static_cast<Eigen::Index>(t.pois.size());
        const bool have_proj = t.proj.rows() == P && t.proj.cols() > 0;
        out.dims[v] = have_proj ? static_cast<int>(t.proj.cols()) : static_cast<int>(P);
        std::vector<double> w(t.pois.size(), 1.0);
        if (have_proj)
            for (Eigen::Index i = 0; i < P; i++) w[static_cast<size_t>(i)] = t.proj.row(i).norm();
        const double hi = *std::max_element(w.begin(), w.end());
        for (size_t i = 0; i < w.size(); i++) {
            const double x = hi > 0 && std::isfinite(hi) ? w[i] / hi : 0.0;
            float& at = out.weight[v][static_cast<size_t>(t.pois[i])];
            at = std::max(at, static_cast<float>(x));   // a point listed twice: its larger weight
        }
        std::vector<size_t> order(w.size());
        std::iota(order.begin(), order.end(), size_t(0));
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return w[a] > w[b]; });
        for (size_t i : order) out.points[v].push_back(t.pois[i]);
    }
    return true;
}

std::vector<float> maxOverVariables(const ModelWeights& w) {
    std::vector<float> m(static_cast<size_t>(w.L), 0.0f);
    for (const auto& c : w.weight)
        for (size_t i = 0; i < c.size() && i < m.size(); i++) m[i] = std::max(m[i], c[i]);
    return m;
}
