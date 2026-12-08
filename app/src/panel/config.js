// Where anonymous run numbers are sent: a Google Apps Script web app that appends rows to the course
// spreadsheet (store/upload_script.gs). Left empty, nothing is uploaded and the panel never asks.
export const UPLOAD_URL = 'https://script.google.com/macros/s/AKfycbwjEA5cBHcfLVUoK9t-X04TPAvJWJ4JLs4CdaxvMDh0vV3kxfpE1iKDZzGRWc88Um2B/exec';

// Public pages (GitHub Pages, built by store/publish_site.py): the student guide and the privacy policy.
export const SITE_URL = 'https://isaacsasson.github.io/flopsforge/';
export const GUIDE_URL = SITE_URL;
export const PRIVACY_URL = `${SITE_URL}privacy.html`;
