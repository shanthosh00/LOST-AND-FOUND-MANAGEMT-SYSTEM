import os
import uuid
import json
import math
import sqlite3
from functools import wraps
from datetime import datetime
from flask import (
    Flask, render_template, request,
    redirect, url_for, flash, session, g
)
from werkzeug.utils import secure_filename
from PIL import Image

# ─────────────────────────────────────────────
# APP CONFIG
# ─────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "lostlink-secret-key-change-in-production"

UPLOAD_FOLDER  = os.path.join("static", "uploads")
ALLOWED_EXT    = {"png", "jpg", "jpeg", "gif", "webp"}
MAX_CONTENT_MB = 5
DATABASE       = "database.db"

app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_MB * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────

def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(error=None):
    db = g.pop("db", None)
    if db:
        db.close()

def query(sql, params=(), one=False):
    cur = get_db().execute(sql, params)
    return cur.fetchone() if one else cur.fetchall()

def execute(sql, params=()):
    db = get_db()
    db.execute(sql, params)
    db.commit()

def init_db():
    db = sqlite3.connect(DATABASE)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS lost_items (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            description TEXT,
            color       TEXT,
            category    TEXT,
            location    TEXT,
            date        TEXT,
            image       TEXT,
            img_data    TEXT,
            reported_by INTEGER,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS found_items (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            description TEXT,
            color       TEXT,
            category    TEXT,
            location    TEXT,
            date        TEXT,
            image       TEXT,
            img_data    TEXT,
            reported_by INTEGER,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role     TEXT DEFAULT 'user'
        );
        INSERT OR IGNORE INTO users (username, password, role)
        VALUES ('admin', 'admin123', 'admin');
        INSERT OR IGNORE INTO users (username, password, role)
        VALUES ('security', 'security123', 'security');
        INSERT OR IGNORE INTO users (username, password, role)
        VALUES ('user1', 'user123', 'user');
    """)
    # migrate: add columns if missing
    for table in ("lost_items", "found_items"):
        for col_def in ("img_data TEXT", "reported_by INTEGER"):
            try:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")
                db.commit()
            except Exception:
                pass
    db.commit()
    db.close()

init_db()


# ─────────────────────────────────────────────
# IMAGE ANALYSIS  (Pillow only — free)
# ─────────────────────────────────────────────

COLOR_NAMES = {
    "red":    (220, 50,  50),
    "orange": (230, 140, 50),
    "yellow": (230, 210, 60),
    "green":  (50,  180, 80),
    "teal":   (50,  170, 170),
    "blue":   (50,  80,  220),
    "purple": (140, 60,  200),
    "pink":   (230, 100, 160),
    "brown":  (140, 85,  50),
    "black":  (25,  25,  25),
    "gray":   (130, 130, 130),
    "white":  (240, 240, 240),
    "silver": (190, 190, 200),
    "gold":   (210, 170, 60),
    "beige":  (220, 200, 170),
}

def _color_distance(c1, c2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))

def _nearest_color_name(rgb):
    return min(COLOR_NAMES, key=lambda n: _color_distance(rgb, COLOR_NAMES[n]))

def _get_dominant_colors(img, n=3):
    thumb = img.convert("RGB").resize((60, 60), Image.LANCZOS)
    quantized = thumb.quantize(colors=n, method=Image.Quantize.MEDIANCUT)
    palette_rgb = quantized.convert("RGB")
    freq = {}
    for px in list(palette_rgb.getdata()):
        name = _nearest_color_name(px)
        freq[name] = freq.get(name, 0) + 1
    seen, result = set(), []
    for name in sorted(freq, key=freq.get, reverse=True):
        if name not in seen:
            seen.add(name); result.append(name)
    return result[:n]

def _brightness(img):
    gray = img.convert("L").resize((32, 32))
    pixels = list(gray.getdata())
    return sum(pixels) / len(pixels)

def _color_histogram(img, bins=8):
    rgb = img.convert("RGB").resize((64, 64))
    step = 256 // bins
    binned = []
    for ch in ("R", "G", "B"):
        hist = rgb.getchannel(ch).histogram()
        for i in range(bins):
            binned.append(sum(hist[i * step:(i + 1) * step]))
    total = sum(binned) or 1
    return [v / total for v in binned]

def _aspect_ratio_bucket(img):
    w, h = img.size
    ratio = w / h
    if ratio > 1.2:   return "landscape"
    elif ratio < 0.8: return "portrait"
    else:             return "square"

def analyze_image(image_path):
    try:
        img = Image.open(image_path)
        colors = _get_dominant_colors(img, n=3)
        brightness = _brightness(img)
        histogram  = _color_histogram(img, bins=8)
        aspect     = _aspect_ratio_bucket(img)
        rgb_img    = img.convert("RGB").resize((32, 32))
        pixels     = list(rgb_img.getdata())
        avg_rgb    = [int(sum(p[i] for p in pixels) / len(pixels)) for i in range(3)]
        bright_label = ("dark" if brightness < 85 else "bright" if brightness > 170 else "medium")
        return {"colors": colors, "brightness": bright_label,
                "histogram": histogram, "aspect": aspect, "avg_rgb": avg_rgb}
    except Exception as e:
        print(f"[IMG] Analysis failed: {e}")
        return {}


# ─────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────

def _histogram_similarity(h1, h2):
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0
    return sum(math.sqrt(a * b) for a, b in zip(h1, h2))

def image_similarity_score(data_a, data_b):
    if not data_a or not data_b:
        return 0
    score = 0.0
    hist_sim = _histogram_similarity(data_a.get("histogram", []), data_b.get("histogram", []))
    score += hist_sim * 20
    shared = set(data_a.get("colors", [])) & set(data_b.get("colors", []))
    score += min(12, len(shared) * 6)
    if data_a.get("brightness") == data_b.get("brightness"):
        score += 5
    if data_a.get("aspect") == data_b.get("aspect"):
        score += 3
    return min(int(score), 40)

def compute_score(lost, found):
    score = 0
    def safe(val): return (val or "").lower().strip()

    if safe(lost["category"]) and safe(lost["category"]) == safe(found["category"]):
        score += 25
    ll, fl = safe(lost["location"]), safe(found["location"])
    if ll and fl and (ll in fl or fl in ll):
        score += 15
    stopwords = {"a","the","an","of","in","at","my","with"}
    lw = set(safe(lost["name"]).split()) - stopwords
    fw = set(safe(found["name"]).split()) - stopwords
    if lw & fw:
        score += min(12, len(lw & fw) * 6)
    if safe(lost["color"]) and safe(lost["color"]) == safe(found["color"]):
        score += 8
    try:
        ld = datetime.strptime(lost["date"],  "%Y-%m-%d")
        fd = datetime.strptime(found["date"], "%Y-%m-%d")
        diff = abs((fd - ld).days)
        score += 5 if diff == 0 else 3 if diff <= 3 else 1 if diff <= 7 else 0
    except Exception:
        pass
    try:
        data_l = json.loads(lost["img_data"])  if lost["img_data"]  else {}
        data_f = json.loads(found["img_data"]) if found["img_data"] else {}
        score += image_similarity_score(data_l, data_f)
    except Exception:
        pass
    return min(score, 100)


# ─────────────────────────────────────────────
# FILE UPLOAD
# ─────────────────────────────────────────────

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def save_upload(file):
    if not file or file.filename == "":
        return ""
    if not allowed_file(file.filename):
        flash("Invalid file type. Allowed: png, jpg, jpeg, gif, webp", "error")
        return ""
    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    file.save(os.path.join(app.config["UPLOAD_FOLDER"], unique_name))
    return unique_name


# ─────────────────────────────────────────────
# REPORT HANDLER
# ─────────────────────────────────────────────

def handle_report(item_type):
    table    = "lost_items" if item_type == "lost" else "found_items"
    name     = request.form.get("name",        "").strip()
    desc     = request.form.get("description", "").strip()
    color    = request.form.get("color",       "").strip()
    category = request.form.get("category",    "").strip()
    location = request.form.get("location",    "").strip()
    date     = request.form.get("date",        "").strip()

    errors = []
    if not name:     errors.append("Item name is required.")
    if not location: errors.append("Location is required.")
    if not date:     errors.append("Date is required.")
    if errors:
        for e in errors: flash(e, "error")
        return None

    image = save_upload(request.files.get("image"))
    img_data = {}
    if image:
        img_path = os.path.join(app.config["UPLOAD_FOLDER"], image)
        img_data = analyze_image(img_path)
        if img_data:
            flash("📷 Image analysed — visual matching enabled!", "info")

    user_id = session.get("user", {}).get("id")
    execute(
        f"INSERT INTO {table} "
        f"(name, description, color, category, location, date, image, img_data, reported_by) "
        f"VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (name, desc, color, category, location, date, image,
         json.dumps(img_data) if img_data else None, user_id)
    )
    flash(f"{'Lost' if item_type == 'lost' else 'Found'} item reported successfully!", "success")
    return redirect(url_for("items"))


# ─────────────────────────────────────────────
# AUTH DECORATORS
# ─────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user"):
            flash("Please log in to continue.", "error")
            return redirect(url_for("choose_role"))
        return f(*args, **kwargs)
    return decorated

def security_required(f):
    """Only security staff or admin can access."""
    @wraps(f)
    def decorated(*args, **kwargs):
        user = session.get("user")
        if not user:
            flash("Please log in to continue.", "error")
            return redirect(url_for("choose_role"))
        if user.get("role") not in ("admin", "security"):
            flash("Access denied. Security staff only.", "error")
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    return decorated

def user_required(f):
    """Regular users (and admin) can access."""
    @wraps(f)
    def decorated(*args, **kwargs):
        user = session.get("user")
        if not user:
            flash("Please log in to continue.", "error")
            return redirect(url_for("choose_role"))
        return f(*args, **kwargs)
    return decorated


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def choose_role():
    """Landing page — choose User or Security/Admin login."""
    if session.get("user"):
        return redirect(url_for("index"))
    return render_template("choose_role.html")


@app.route("/home")
@login_required
def index():
    lost_count  = query("SELECT COUNT(*) as c FROM lost_items",  one=True)["c"]
    found_count = query("SELECT COUNT(*) as c FROM found_items", one=True)["c"]
    recent_lost  = query("SELECT *, 'lost'  as type FROM lost_items  ORDER BY id DESC LIMIT 3")
    recent_found = query("SELECT *, 'found' as type FROM found_items ORDER BY id DESC LIMIT 3")
    all_lost  = query("SELECT * FROM lost_items")
    all_found = query("SELECT * FROM found_items")
    match_count = sum(
        1 for l in all_lost for f in all_found
        if compute_score(l, f) >= 50
    )
    stats = {"lost_count": lost_count, "found_count": found_count, "match_count": match_count}
    return render_template("index.html", stats=stats,
                           recent_items=list(recent_lost) + list(recent_found))


@app.route("/login/<role>", methods=["GET", "POST"])
def login(role):
    """Login page — role is 'user' or 'security'."""
    if role not in ("user", "security"):
        return redirect(url_for("choose_role"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        user = query(
            "SELECT * FROM users WHERE username = ? AND password = ?",
            (username, password), one=True
        )
        if user:
            # Enforce role gate: security login page → must be admin or security
            if role == "security" and user["role"] not in ("admin", "security"):
                flash("This login is for security staff only.", "error")
                return render_template("login.html", role=role)
            # user login page → all roles allowed
            session["user"] = {
                "id": user["id"],
                "username": user["username"],
                "role": user["role"]
            }
            flash(f"Welcome back, {user['username']}!", "success")
            return redirect(url_for("index"))
        flash("Invalid username or password.", "error")
    return render_template("login.html", role=role)


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("You have been logged out.", "success")
    return redirect(url_for("choose_role"))


@app.route("/report_lost", methods=["GET", "POST"])
@user_required
def report_lost():
    if request.method == "POST":
        result = handle_report("lost")
        if result:
            return result
    return render_template("report_lost.html")


@app.route("/report_found", methods=["GET", "POST"])
@security_required
def report_found():
    if request.method == "POST":
        result = handle_report("found")
        if result:
            return result
    return render_template("report_found.html")


@app.route("/items")
@login_required
def items():
    lost_items  = query("SELECT *, 'lost'  as type FROM lost_items  ORDER BY id DESC")
    found_items = query("SELECT *, 'found' as type FROM found_items ORDER BY id DESC")
    lost_list   = list(lost_items)
    found_list  = list(found_items)

    # Pre-compute every lost↔found score so the template has exact server scores.
    # scores[lost_id][found_id] = score
    all_lost_raw  = query("SELECT * FROM lost_items")
    all_found_raw = query("SELECT * FROM found_items")

    scores = {}       # { lost_id: { found_id: score } }
    reasons = {}      # { lost_id: { found_id: [reason, ...] } }

    for l in all_lost_raw:
        scores[l["id"]]  = {}
        reasons[l["id"]] = {}
        for f in all_found_raw:
            sc = compute_score(l, f)
            scores[l["id"]][f["id"]] = sc

            # Build reason list (same logic as /matches)
            r = []
            if (l["category"] or "").lower() == (f["category"] or "").lower() and l["category"]:
                r.append(f"same category ({l['category']})")
            ll2 = (l["location"] or "").lower()
            fl2 = (f["location"] or "").lower()
            if ll2 and fl2 and (ll2 in fl2 or fl2 in ll2):
                r.append("similar location")
            stopwords = {"a","the","an","of","in","at","my","with"}
            lw = set((l["name"] or "").lower().split()) - stopwords
            fw = set((f["name"] or "").lower().split()) - stopwords
            if lw & fw:
                r.append(f"name: \"{', '.join(lw & fw)}\"")
            if (l["color"] or "").lower() == (f["color"] or "").lower() and l["color"]:
                r.append(f"same color ({l['color']})")
            try:
                data_l = json.loads(l["img_data"]) if l["img_data"] else {}
                data_f = json.loads(f["img_data"]) if f["img_data"] else {}
                if data_l and data_f:
                    shared_colors = set(data_l.get("colors",[])) & set(data_f.get("colors",[]))
                    if shared_colors:
                        r.append(f"matching colors ({', '.join(shared_colors)})")
                    if data_l.get("brightness") == data_f.get("brightness"):
                        r.append(f"similar brightness ({data_l['brightness']})")
            except Exception:
                pass
            reasons[l["id"]][f["id"]] = r

    return render_template(
        "items.html",
        items=lost_list + found_list,
        scores=scores,
        reasons=reasons,
    )


@app.route("/matches")
@login_required
def matches():
    all_lost  = query("SELECT * FROM lost_items")
    all_found = query("SELECT * FROM found_items")
    matches_list = []
    for l in all_lost:
        for f in all_found:
            score = compute_score(l, f)
            if score >= 50:
                reasons = []
                if (l["category"] or "").lower() == (f["category"] or "").lower() and l["category"]:
                    reasons.append(f"same category ({l['category']})")
                ll = (l["location"] or "").lower()
                fl = (f["location"] or "").lower()
                if ll and fl and (ll in fl or fl in ll):
                    reasons.append("similar location")
                stopwords = {"a","the","an","of","in","at","my","with"}
                lw = set((l["name"] or "").lower().split()) - stopwords
                fw = set((f["name"] or "").lower().split()) - stopwords
                if lw & fw:
                    reasons.append(f"matching name words ({', '.join(lw & fw)})")
                img_powered = False
                try:
                    data_l = json.loads(l["img_data"]) if l["img_data"] else {}
                    data_f = json.loads(f["img_data"]) if f["img_data"] else {}
                    if data_l and data_f:
                        img_powered = True
                        shared_colors = set(data_l.get("colors",[])) & set(data_f.get("colors",[]))
                        if shared_colors:
                            reasons.append(f"📷 matching colors ({', '.join(shared_colors)})")
                        if data_l.get("brightness") == data_f.get("brightness"):
                            reasons.append(f"📷 similar brightness ({data_l['brightness']})")
                        hist_sim = _histogram_similarity(
                            data_l.get("histogram", []), data_f.get("histogram", []))
                        if hist_sim > 0.85:
                            reasons.append("📷 very similar color pattern")
                        elif hist_sim > 0.70:
                            reasons.append("📷 similar color pattern")
                except Exception:
                    pass
                matches_list.append({
                    "lost_id":        l["id"],
                    "lost_name":      l["name"],
                    "lost_location":  l["location"],
                    "lost_date":      l["date"],
                    "lost_category":  l["category"],
                    "lost_image":     l["image"],
                    "found_id":       f["id"],
                    "found_name":     f["name"],
                    "found_location": f["location"],
                    "found_date":     f["date"],
                    "found_category": f["category"],
                    "found_image":    f["image"],
                    "score":          score,
                    "status":         "pending",
                    "reasons":        reasons,
                    "ai_powered":     img_powered,
                })
    matches_list.sort(key=lambda m: m["score"], reverse=True)
    return render_template("matches.html", matches=matches_list)


@app.route("/delete/<string:item_type>/<int:item_id>", methods=["POST"])
@security_required
def delete_item(item_type, item_id):
    if item_type not in ("lost", "found"):
        flash("Invalid item type.", "error")
        return redirect(url_for("items"))
    table = "lost_items" if item_type == "lost" else "found_items"
    row = query(f"SELECT image FROM {table} WHERE id = ?", (item_id,), one=True)
    if row and row["image"]:
        img_path = os.path.join(app.config["UPLOAD_FOLDER"], row["image"])
        if os.path.exists(img_path):
            os.remove(img_path)
    execute(f"DELETE FROM {table} WHERE id = ?", (item_id,))
    flash("Item deleted.", "success")
    return redirect(url_for("items"))


@app.errorhandler(413)
def file_too_large(e):
    flash(f"File too large. Maximum size is {MAX_CONTENT_MB}MB.", "error")
    return redirect(request.referrer or url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
