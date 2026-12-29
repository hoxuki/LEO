/**
 * LEO — Google Drive backup for saved pours (Apps Script web app).
 *
 * The app's local journal (data/journal/) stays the source of truth. When
 * POUR_WEBHOOK_URL is set, every "Save Pour" is also mirrored here so pours
 * from any machine or phone land in ONE Drive folder, ready to pull back
 * down for retraining:  python scripts/fetch_drive.py
 *
 * Layout inside the folder (all created on first use):
 *   LEO pours              the sheet: one row per saved pour
 *   images/<Design>/       the photos, grouped by design (Heart, Tulip, ...)
 *
 *   POST  {id, filename, imageBase64, timestamp, barista, label, rating,
 *          overall, contrast, definition, symmetry, centering, coverage,
 *          texture, sheen, crema [, token]}
 *         -> stores the image under images/<label>/ and appends a row.
 *   GET   ?list=1        -> {pours: [row, ...]}  (one row per saved pour)
 *   GET   ?image=<fileId> -> {id, mime, base64}   (only photos this script
 *                           stored — never arbitrary Drive files)
 *   GET   ?tidy=1        -> {status: "ok", moved: n}  (files root photos
 *                           into images/<Design>/)
 *   GET                  -> {status: "ok", pours: <count>}
 *
 * Security model: the web app runs as YOU with access "Anyone", so the
 * deployment URL is a secret — never commit it. Two optional hardening
 * steps, both recommended:
 *   • Script properties (Project Settings -> Script properties):
 *       FOLDER_ID  your Drive folder id   (so it need not live in this file)
 *       TOKEN      a long random string   (then every call must carry it:
 *                  POST body "token" / GET ?token=..., and the app's secret
 *                  POUR_WEBHOOK_TOKEN must hold the same value)
 *   • Keep the sheet and folder unshared; the script only ever serves
 *     photos it stored itself.
 *
 * One-time setup:
 *   1. script.google.com -> New project -> paste this file -> save.
 *   2. Set FOLDER_ID (below, or as a script property) to your folder's id.
 *   3. Deploy -> New deployment -> Web app
 *        Execute as: Me    |    Who has access: Anyone
 *      Authorise when asked (Drive + Sheets scopes).
 *   4. Copy the deployment URL into the app:
 *        .streamlit/secrets.toml      ->  POUR_WEBHOOK_URL = "<url>"
 *   After ANY edit to this file: Deploy -> Manage deployments -> edit ->
 *   Version: New version -> Deploy (the URL stays the same).
 */

var DEFAULT_FOLDER_ID = '';
var SHEET_FILE_NAME = 'LEO pours';
var SHEET_NAME = 'pours';
var IMAGES_FOLDER_NAME = 'images';
var UNSORTED = 'Unsorted';
var MAX_IMAGE_BASE64 = 16 * 1024 * 1024;   // ~12 MB of JPEG is more than any pour needs
var MAX_TEXT = 120;                         // longest free-text cell we accept

// Sheet columns == the app's journal/retraining columns, plus Drive refs.
var COLUMNS = [
  'id', 'timestamp', 'barista', 'label', 'rating', 'overall',
  'contrast', 'definition', 'symmetry', 'centering', 'coverage', 'texture',
  'sheen', 'crema', 'filename', 'fileId', 'imageUrl',
];
var NUMERIC = {timestamp: 1, rating: 1, overall: 1, contrast: 1, definition: 1,
               symmetry: 1, centering: 1, coverage: 1, texture: 1, sheen: 1, crema: 1};

function _prop(name) {
  return PropertiesService.getScriptProperties().getProperty(name) || '';
}

function _folder() {
  var id = _prop('FOLDER_ID') || DEFAULT_FOLDER_ID;
  if (!id) throw new Error('Set FOLDER_ID (a script property, or DEFAULT_FOLDER_ID above) to your Drive folder id.');
  return DriveApp.getFolderById(id);
}

function _subfolder(parent, name) {
  var it = parent.getFoldersByName(name);
  return it.hasNext() ? it.next() : parent.createFolder(name);
}

/** images/<Design>/ — a folder name that is safe for Drive. */
function _imageFolder(label) {
  var safe = String(label || '').replace(/[\\\/:*?"<>|]/g, '-').trim().slice(0, 40) || UNSORTED;
  return _subfolder(_subfolder(_folder(), IMAGES_FOLDER_NAME), safe);
}

/** The "LEO pours" spreadsheet inside the folder; created on first use. */
function _sheet() {
  var props = PropertiesService.getScriptProperties();
  var id = props.getProperty('SHEET_ID');
  var ss = null;
  if (id) {
    try { ss = SpreadsheetApp.openById(id); } catch (err) { ss = null; }
  }
  if (!ss) {
    var folder = _folder();
    var it = folder.getFilesByName(SHEET_FILE_NAME);
    if (it.hasNext()) {
      ss = SpreadsheetApp.openById(it.next().getId());
    } else {
      ss = SpreadsheetApp.create(SHEET_FILE_NAME);
      var file = DriveApp.getFileById(ss.getId());
      folder.addFile(file);
      DriveApp.getRootFolder().removeFile(file);
    }
    props.setProperty('SHEET_ID', ss.getId());
  }
  var sheet = ss.getSheetByName(SHEET_NAME);
  if (!sheet) {
    sheet = ss.getSheets()[0];
    sheet.setName(SHEET_NAME);
    sheet.appendRow(COLUMNS);
  }
  if (sheet.getLastRow() === 0) sheet.appendRow(COLUMNS);
  return sheet;
}

function _json(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj))
      .setMimeType(ContentService.MimeType.JSON);
}

function _rows() {
  var values = _sheet().getDataRange().getValues();
  var header = values.shift() || [];
  return values.map(function (row) {
    var rec = {};
    header.forEach(function (col, i) { rec[col] = row[i]; });
    return rec;
  });
}

// ── input hygiene ──────────────────────────────────────────────────────────
/** Ids and filenames: letters, digits, _ . - only; no leading dot; short. */
function _safeName(value, fallback) {
  var s = String(value || '').trim();
  if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$/.test(s)) return fallback;
  return s;
}

/**
 * A value that is safe to write into a spreadsheet cell: numbers stay
 * numbers, text is truncated and can never start a formula (=, +, -, @,
 * tab, CR) — otherwise anyone who can reach this URL could plant
 * =IMPORTXML(...) in the owner's sheet.
 */
function _cell(col, value) {
  if (value === undefined || value === null) return '';
  if (NUMERIC[col]) {
    var n = Number(value);
    return isFinite(n) ? n : '';
  }
  var s = String(value).replace(/[\r\n\t]/g, ' ').slice(0, MAX_TEXT);
  return /^[=+\-@]/.test(s) ? "'" + s : s;
}

/** Shared-secret check: only enforced when the TOKEN property is set. */
function _authorised(token) {
  var expected = _prop('TOKEN');
  return !expected || String(token || '') === expected;
}

/** Save Pour: store the image under images/<label>/, append the row (idempotent on id). */
function doPost(e) {
  try {
    var p = JSON.parse(e.postData.contents);
    if (!_authorised(p.token)) return _json({status: 'error', message: 'unauthorised'});
    var id = _safeName(p.id, '') || ('r' + Date.now());
    var dup = _rows().some(function (r) { return String(r.id) === id; });
    if (dup) return _json({status: 'duplicate', id: id});

    var fileId = '', imageUrl = '';
    var filename = _safeName(p.filename, id + '.jpg');
    if (p.imageBase64) {
      if (String(p.imageBase64).length > MAX_IMAGE_BASE64) {
        return _json({status: 'error', message: 'image too large'});
      }
      var blob = Utilities.newBlob(Utilities.base64Decode(p.imageBase64),
                                   'image/jpeg', filename);
      var file = _imageFolder(p.label).createFile(blob);
      fileId = file.getId();
      imageUrl = file.getUrl();
    }
    _sheet().appendRow(COLUMNS.map(function (col) {
      if (col === 'id') return id;
      if (col === 'filename') return filename;
      if (col === 'fileId') return fileId;
      if (col === 'imageUrl') return imageUrl;
      return _cell(col, p[col]);
    }));
    return _json({status: 'success', id: id, fileId: fileId});
  } catch (err) {
    return _json({status: 'error', message: String(err)});
  }
}

/** Pull side: list rows, fetch one of OUR photos, or tidy. */
function doGet(e) {
  try {
    var q = (e && e.parameter) || {};
    if (!_authorised(q.token)) return _json({status: 'error', message: 'unauthorised'});
    if (q.image) {
      // Only serve files this script stored (their ids are in the sheet):
      // the script runs with the owner's Drive rights, so an unchecked id
      // would let anyone with the URL read any of the owner's files.
      var wanted = String(q.image);
      var known = _rows().some(function (r) { return String(r.fileId) === wanted; });
      if (!known) return _json({status: 'error', message: 'unknown image'});
      var file = DriveApp.getFileById(wanted);
      var blob = file.getBlob();
      return _json({id: file.getId(), mime: blob.getContentType(),
                    base64: Utilities.base64Encode(blob.getBytes())});
    }
    if (q.tidy) return _json({status: 'ok', moved: tidy()});
    var rows = _rows();
    if (q.list) return _json({pours: rows});
    return _json({status: 'ok', pours: rows.length});
  } catch (err) {
    return _json({status: 'error', message: String(err)});
  }
}

/**
 * One-off housekeeping (open ?tidy=1, or Run -> tidy in the editor): move
 * photos that an earlier version of this script dropped at the folder root
 * into images/<Design>/, using the sheet to look up each photo's design.
 * Sheet rows keep working — a file's id and URL survive the move.
 */
function tidy() {
  var labelByFileId = {};
  _rows().forEach(function (r) { if (r.fileId) labelByFileId[String(r.fileId)] = r.label; });
  var moved = 0;
  var files = _folder().getFiles();
  while (files.hasNext()) {
    var f = files.next();
    if (String(f.getMimeType()).indexOf('image/') !== 0) continue;   // leave the sheet alone
    f.moveTo(_imageFolder(labelByFileId[f.getId()] || UNSORTED));
    moved++;
  }
  Logger.log('moved ' + moved + ' photo(s) into ' + IMAGES_FOLDER_NAME + '/');
  return moved;
}
