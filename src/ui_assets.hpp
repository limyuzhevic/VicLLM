// The Vic Studio web UI, embedded in the binary.
//
// Source of truth: web/index.html, web/app.css, web/app.js, web/crew.js,
// web/gallery.js, web/mcp.js, web/logo.svg.
// Regenerate with `make assets`; tests check the embedded copy matches disk.
#pragma once

namespace vic {

const char* ui_index_html();
const char* ui_app_css();
const char* ui_app_js();
const char* ui_crew_js();
const char* ui_gallery_js();
const char* ui_mcp_js();
const char* ui_logo_svg();

}  // namespace vic
