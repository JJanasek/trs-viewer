#pragma once
// What every registry of the module framework has in common: entries by a
// stable id, kept in registration order, added once from a file-level static
//
//     static const RegisterAnalysis reg({ ... });
//
// The registries (analysis, chain step, transform, file format) derive from
// Registry<Info> and add their own checks in add().

#include <QString>
#include <QStringList>

#include <algorithm>
#include <cstdio>
#include <vector>

template <class Info>
class Registry {
public:
    using InfoType = Info;

    // In registration order.
    const std::vector<Info>& all() const { return infos_; }

    // "id: why" of every entry refused since startup (also on stderr): the
    // contract test fails on any, so a module that doesn't register is seen.
    const QStringList& refused() const { return refused_; }

    const Info* find(const QString& id) const {
        for (const Info& i : infos_)
            if (i.id == id) return &i;
        return nullptr;
    }

    // In menu order: by Info::order, then by id, so a menu never depends on
    // link order.
    std::vector<const Info*> sorted() const {
        std::vector<const Info*> out;
        out.reserve(infos_.size());
        for (const Info& i : infos_) out.push_back(&i);
        std::sort(out.begin(), out.end(), [](const Info* a, const Info* b) {
            return a->order != b->order ? a->order < b->order : a->id < b->id;
        });
        return out;
    }

protected:
    // Adds `info` unless its id is empty or taken, or `problem` says why it
    // can't be used; a refusal is reported on stderr as "<what> registry: ...".
    bool accept(Info info, const char* what, const char* problem = nullptr) {
        if (!problem) problem = info.id.isEmpty() ? "no id" : find(info.id) ? "id already taken" : nullptr;
        if (problem) {
            std::fprintf(stderr, "%s registry: \"%s\" not registered (%s)\n", what, qPrintable(info.id), problem);
            refused_ << QString("%1: %2").arg(info.id, QString::fromUtf8(problem));
            return false;
        }
        infos_.push_back(std::move(info));
        return true;
    }

    std::vector<Info> infos_;
    QStringList refused_;
};

// Adds an entry to registry R from a file-level static.
template <class R>
struct Registrar {
    explicit Registrar(typename R::InfoType info) { R::instance().add(std::move(info)); }
};
