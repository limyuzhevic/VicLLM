// The model gallery: browse the curated list, import one, convert it.
//
// Import is download -> register -> convert, and the last two steps reuse the
// existing job machinery, so the progress bar and the job list behave exactly
// like a model that was added by hand.
#include <filesystem>
#include <thread>

#include "gallery.hpp"
#include "studio.hpp"

namespace vic {
namespace {

namespace fs = std::filesystem;

void send_json(http::Response& res, int status, const json::Value& body) {
    const std::string text = json::dump(body);
    if (res.open(status, "application/json", static_cast<long long>(text.size()))) res.write(text);
}

void send_error(http::Response& res, int status, const std::string& message) {
    json::Value body = json::Value::object_of();
    body.set("error", json::Value::string_of(message));
    send_json(res, status, body);
}

json::Value gallery_json(const GalleryModel& model) {
    json::Value v = json::Value::object_of();
    v.set("id", json::Value::string_of(model.id));
    v.set("name", json::Value::string_of(model.name));
    v.set("emoji", json::Value::string_of(model.emoji));
    v.set("params", json::Value::string_of(model.params));
    v.set("repo", json::Value::string_of(model.repo));
    v.set("arch", json::Value::string_of(model.arch));
    v.set("license", json::Value::string_of(model.license));
    v.set("size_mb", json::Value::number_of(model.size_mb));
    v.set("gated", json::Value::boolean_of(model.gated));
    v.set("notes", json::Value::string_of(model.notes));
    v.set("downloads", json::Value::number_of(static_cast<double>(model.downloads)));
    v.set("likes", json::Value::number_of(static_cast<double>(model.likes)));
    v.set("runnable", json::Value::boolean_of(model.runnable));
    v.set("source", json::Value::string_of(model.source));
    json::Value tags = json::Value::array_of();
    for (const std::string& tag : model.tags) tags.array.push_back(json::Value::string_of(tag));
    v.set("tags", std::move(tags));
    return v;
}

}  // namespace

void Studio::api_gallery(const http::Request& req, http::Response& res) {
    if (req.method != "GET" && req.method != "POST") {
        send_error(res, 405, "use GET or POST");
        return;
    }
    if (req.method == "GET" && req.path.rfind("/api/gallery/search", 0) == 0) {
        const std::string query = req.param("q");
        int limit = 30;
        if (const std::string raw = req.param("limit"); !raw.empty()) {
            try {
                limit = std::stoi(raw);
            } catch (const std::exception&) {
                limit = 30;
            }
        }
        std::string error;
        std::vector<GalleryModel> hits = gallery_search(query, limit, &error);
        json::Value list = json::Value::array_of();
        for (const GalleryModel& model : hits) list.array.push_back(gallery_json(model));
        json::Value out = json::Value::object_of();
        out.set("models", std::move(list));
        out.set("query", json::Value::string_of(query));
        out.set("api", json::Value::string_of(gallery_api_base()));
        if (!error.empty()) out.set("error", json::Value::string_of(error));
        send_json(res, 200, out);
        return;
    }
    if (req.method == "GET") {
        json::Value list = json::Value::array_of();
        for (const GalleryModel& model : gallery_models()) {
            json::Value item = gallery_json(model);
            const std::string dir = (fs::path(options_.models_dir) / ("hf-" + model.id)).string();
            item.set("dir", json::Value::string_of(dir));
            item.set("downloaded", json::Value::boolean_of(fs::exists(dir + "/config.json")));
            list.array.push_back(std::move(item));
        }
        json::Value out = json::Value::object_of();
        out.set("models", std::move(list));
        out.set("base", json::Value::string_of(gallery_base()));
        out.set("models_dir", json::Value::string_of(options_.models_dir));
        send_json(res, 200, out);
        return;
    }

    json::Value body;
    try {
        body = req.body.empty() ? json::Value::object_of() : json::parse(req.body);
    } catch (const std::exception& e) {
        send_error(res, 400, std::string("bad JSON: ") + e.what());
        return;
    }
    const std::string id = body.find("id") != nullptr ? body.find("id")->str_or("") : "";
    const GalleryModel* found = gallery_find(id);
    GalleryModel from_hub;
    if (found == nullptr) {
        // A live search hit: any "org/name" repo can be imported by name.
        const std::string repo = body.find("repo") != nullptr ? body.find("repo")->str_or("") : "";
        if (repo.find('/') == std::string::npos || repo.find("..") != std::string::npos) {
            send_error(res, 404, "unknown gallery model");
            return;
        }
        from_hub.repo = repo;
        from_hub.name = repo.substr(repo.rfind('/') + 1);
        from_hub.source = "hub";
        from_hub.id = "hub-";
        for (char c : repo) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
                            c == '_' || c == '.';
            from_hub.id.push_back(ok ? c : '-');
        }
        found = &from_hub;
    }
    const GalleryModel& model = *found;
    const std::string job = start_import(model);
    json::Value out = json::Value::object_of();
    out.set("job", json::Value::string_of(job));
    out.set("model", gallery_json(model));
    out.set("dir", json::Value::string_of((fs::path(options_.models_dir) / ("hf-" + model.id)).string()));
    send_json(res, 200, out);
}

std::string Studio::start_import(const GalleryModel& model) {
    JobState job;
    job.id = "j" + std::to_string(++job_counter_);
    job.kind = "download";
    job.model = model.id;
    job.label = "Import " + model.name;
    job.state = "running";
    job.message = "starting";
    {
        std::lock_guard<std::mutex> lock(mu_);
        jobs_.push_back(job);
        if (jobs_.size() > 32) jobs_.erase(jobs_.begin());
    }

    const std::string job_id = job.id;
    const std::string dir = (fs::path(options_.models_dir) / ("hf-" + model.id)).string();
    std::thread([this, model, dir, job_id] {
        const auto update = [&](const std::string& message, int percent) {
            std::lock_guard<std::mutex> lock(mu_);
            for (JobState& j : jobs_) {
                if (j.id != job_id) continue;
                j.message = message;
                if (percent >= 0) j.percent = percent;
            }
        };
        const auto finish = [&](const std::string& state, const std::string& message) {
            std::lock_guard<std::mutex> lock(mu_);
            for (JobState& j : jobs_) {
                if (j.id != job_id) continue;
                j.state = state;
                j.message = message;
                if (state == "done") j.percent = 100;
            }
            if (state == "failed") last_error_ = message;
        };

        std::string error;
        update("downloading " + model.repo, 1);
        const bool ok = gallery_download(
            model, dir,
            [&](int percent, const std::string& what) {
                update(what, percent > 0 ? percent : -1);
            },
            &error);
        if (!ok) {
            finish("failed", error);
            return;
        }

        update("registering the checkpoint", 96);
        std::string add_error;
        if (!models_.add(dir, &add_error)) {
            // Importing twice is not a failure: the files are already there.
            if (add_error.rfind("already added", 0) != 0) {
                finish("failed", add_error);
                return;
            }
        }
        models_.refresh();
        std::string model_id;
        for (const ModelEntry& entry : models_.entries()) {
            if (entry.path == dir) model_id = entry.id;
        }
        if (model_id.empty()) {
            finish("failed", "the downloaded checkpoint did not register");
            return;
        }
        finish("done", "downloaded " + model.repo + " to " + dir);
        // The conversion is its own job, with its own progress bar.
        start_job("convert", model_id, "Convert " + model.name);
    }).detach();
    return job_id;
}

}  // namespace vic
