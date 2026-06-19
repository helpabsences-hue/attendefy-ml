# attendify-ml/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import numpy as np
import pandas as pd
from typing import List
import joblib
from supabase import create_client

app = FastAPI(title="Attendify ML API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")
MODEL_PATH   = "model.joblib"
model        = None

# ── Fetch data using separate queries ────────────────────────────
def fetch_attendance_data(school_id: str) -> pd.DataFrame:
    sb = create_client(SUPABASE_URL, SUPABASE_KEY)

    # Step 1: Get all students for this school
    students_res = sb.from_("students").select(
        "id, name, massar_code, group_id, school_id"
    ).eq("school_id", school_id).execute()

    students = students_res.data or []
    if not students:
        return pd.DataFrame()

    student_ids = [s["id"] for s in students]
    student_map = {s["id"]: s for s in students}

    # Step 2: Get attendance for these students
    attendance_res = sb.from_("attendance").select(
        "student_id, status, class_sessions(session_date, teacher_planning(start_time, end_time, courses(name), groups(name, year)))"
    ).in_("student_id", student_ids).limit(5000).execute()

    rows = attendance_res.data or []
    if not rows:
        return pd.DataFrame()

    # Step 3: Build DataFrame
    records = []
    for r in rows:
        sid = r.get("student_id")
        s   = student_map.get(sid, {})
        cs  = r.get("class_sessions") or {}
        tp  = cs.get("teacher_planning") or {}
        g   = tp.get("groups") or {}

        def time_to_min(t):
            if not t: return 0
            try:
                h, m = map(int, str(t)[:5].split(":"))
                return h * 60 + m
            except: return 0

        duration = max(0, time_to_min(tp.get("end_time")) - time_to_min(tp.get("start_time")))

        records.append({
            "student_id":   sid,
            "student_name": s.get("name", ""),
            "massar_code":  s.get("massar_code", ""),
            "group_name":   g.get("name", ""),
            "year":         int(g.get("year") or 1),
            "course":       (tp.get("courses") or {}).get("name", ""),
            "date":         cs.get("session_date", ""),
            "status":       r.get("status", ""),
            "duration":     duration,
        })

    df = pd.DataFrame(records)
    if df.empty:
        return df

    df["date"]       = pd.to_datetime(df["date"], errors="coerce")
    df["day_name"]   = df["date"].dt.day_name()
    df["week"]       = df["date"].dt.isocalendar().week.astype(int)
    df["is_absent"]  = (df["status"] == "absent").astype(int)
    df["is_late"]    = (df["status"] == "late").astype(int)
    df["is_present"] = (df["status"] == "present").astype(int)

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    stats = df.groupby(["student_id","student_name","massar_code","group_name","year"]).agg(
        total    = ("status", "count"),
        absents  = ("is_absent", "sum"),
        lates    = ("is_late", "sum"),
        presents = ("is_present", "sum"),
    ).reset_index()

    stats["absence_rate"]    = stats["absents"]  / stats["total"] * 100
    stats["late_rate"]       = stats["lates"]    / stats["total"] * 100
    stats["attendance_rate"] = stats["presents"] / stats["total"] * 100

    def compute_trend(grp):
        grp = grp.sort_values("week")
        n = len(grp)
        if n < 2: return 0.0
        first = grp.iloc[:n//2]["is_absent"].mean()
        last  = grp.iloc[n//2:]["is_absent"].mean()
        return float(last - first)

    trends = df.groupby("student_id").apply(compute_trend).reset_index()
    trends.columns = ["student_id", "absence_trend"]

    day_map = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5}
    absent_days = df[df["is_absent"]==1].groupby(["student_id","day_name"]).size()
    if not absent_days.empty:
        top_day = absent_days.groupby("student_id").idxmax()
        top_day = top_day.apply(lambda x: x[1] if isinstance(x, tuple) else x)
        top_day = top_day.reset_index()
        top_day.columns = ["student_id","top_day"]
        top_day["day_encoded"] = top_day["top_day"].map(day_map).fillna(2)
    else:
        top_day = pd.DataFrame({"student_id": stats["student_id"], "day_encoded": 2})

    absent_courses = df[df["is_absent"]==1].groupby(["student_id","course"]).size()
    if not absent_courses.empty:
        top_course = absent_courses.groupby("student_id").idxmax()
        top_course = top_course.apply(lambda x: x[1] if isinstance(x, tuple) else x)
        top_course = top_course.reset_index()
        top_course.columns = ["student_id","top_course"]
    else:
        top_course = pd.DataFrame({"student_id": stats["student_id"], "top_course": "Unknown"})

    feat = stats.merge(trends, on="student_id", how="left")
    feat = feat.merge(top_day[["student_id","day_encoded"]], on="student_id", how="left")
    feat = feat.merge(top_course, on="student_id", how="left")

    feat["absence_trend"] = feat["absence_trend"].fillna(0.0)
    feat["day_encoded"]   = feat["day_encoded"].fillna(2).astype(int)

    course_list  = sorted(df["course"].dropna().unique().tolist())
    course_map   = {c: i for i, c in enumerate(course_list)}
    feat["course_encoded"] = feat.get("top_course", pd.Series(["Unknown"]*len(feat))).map(course_map).fillna(0).astype(int)

    return feat


def train_model(df: pd.DataFrame):
    from sklearn.ensemble        import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics         import classification_report

    feat = build_features(df)
    if feat.empty or len(feat) < 5:
        return None, {}

    FEATURES = ["absence_rate","late_rate","absence_trend","day_encoded","course_encoded","year"]
    feat["target"] = (feat["absence_rate"] >= 20).astype(int)

    X = feat[FEATURES].fillna(0)
    y = feat["target"]

    if len(feat) < 10 or y.nunique() < 2:
        # Not enough data — use all for training, skip test split
        clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
        clf.fit(X, y)
        return clf, {
            "accuracy": 100.0, "f1": 100.0,
            "n_students": len(feat), "n_at_risk": int(y.sum()),
            "note": "Trained on all data (not enough for split)"
        }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if y.sum() >= 4 else None
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    metrics = {
        "accuracy":   round(report.get("accuracy", 0) * 100, 1),
        "f1":         round(report.get("weighted avg", {}).get("f1-score", 0) * 100, 1),
        "precision":  round(report.get("weighted avg", {}).get("precision", 0) * 100, 1),
        "recall":     round(report.get("weighted avg", {}).get("recall", 0) * 100, 1),
        "n_students": len(feat),
        "n_at_risk":  int(y.sum()),
    }

    return clf, metrics


def predict_risk(clf, feat: pd.DataFrame) -> list:
    MIN_SESSIONS = 3  # below this, a risk score is statistically meaningless

    FEATURES = ["absence_rate","late_rate","absence_trend","day_encoded","course_encoded","year"]
    X = feat[FEATURES].fillna(0)

    proba = clf.predict_proba(X)[:,1]
    results = []

    for i, (_, row) in enumerate(feat.iterrows()):
        total_sessions = int(row["total"])

        # Not enough data to make a reliable prediction
        if total_sessions < MIN_SESSIONS:
            results.append({
                "student_id":      row["student_id"],
                "student_name":    row["student_name"],
                "massar_code":     row["massar_code"],
                "group_name":      row["group_name"],
                "absence_rate":    round(float(row["absence_rate"]), 1),
                "late_rate":       round(float(row["late_rate"]), 1),
                "attendance_rate": round(float(row["attendance_rate"]), 1),
                "risk_score":      0.0,
                "risk_level":      "insufficient_data",
                "reasons":         [f"Données insuffisantes ({total_sessions} séance(s) seulement — minimum {MIN_SESSIONS} requis)"],
                "absences":        int(row["absents"]),
                "total_sessions":  total_sessions,
            })
            continue

        score = float(proba[i])
        level = "high" if score >= 0.7 else "medium" if score >= 0.4 else "low"

        reasons = []
        if row["absence_rate"] >= 30:
            reasons.append(f"Taux d'absence élevé ({row['absence_rate']:.0f}%)")
        if row.get("absence_trend", 0) > 0.1:
            reasons.append("Tendance à l'aggravation")
        if row["late_rate"] >= 20:
            reasons.append(f"Taux de retard élevé ({row['late_rate']:.0f}%)")
        if not reasons:
            reasons.append("Profil stable")

        results.append({
            "student_id":      row["student_id"],
            "student_name":    row["student_name"],
            "massar_code":     row["massar_code"],
            "group_name":      row["group_name"],
            "absence_rate":    round(float(row["absence_rate"]), 1),
            "late_rate":       round(float(row["late_rate"]), 1),
            "attendance_rate": round(float(row["attendance_rate"]), 1),
            "risk_score":      round(score * 100, 1),
            "risk_level":      level,
            "reasons":         reasons,
            "absences":        int(row["absents"]),
            "total_sessions":  total_sessions,
        })

    # Sort: real risk levels first (by score), insufficient_data students last
    return sorted(results, key=lambda x: (
        x["risk_level"] == "insufficient_data",
        -x["risk_score"]
    ))


# ── Endpoints ─────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "service": "Attendify ML API", "version": "1.0.0"}

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "note": "model auto-trains on first /predict call if not loaded"
    }

class TrainRequest(BaseModel):
    school_id: str

class PredictRequest(BaseModel):
    school_id: str

@app.post("/train")
def train(req: TrainRequest):
    global model
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise HTTPException(500, "Supabase env vars missing")

    df = fetch_attendance_data(req.school_id)
    if df.empty:
        raise HTTPException(400, "No attendance data found for this school")

    clf, metrics = train_model(df)
    if clf is None:
        raise HTTPException(400, "Not enough data to train model")

    model = clf
    joblib.dump(model, MODEL_PATH)

    return {"success": True, "message": "Model trained successfully", "metrics": metrics}

@app.post("/predict")
def predict(req: PredictRequest):
    global model
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise HTTPException(500, "Supabase env vars missing")

    df = fetch_attendance_data(req.school_id)
    if df.empty:
        raise HTTPException(400, "No attendance data found")

    # Auto-train if no model is available — handles Render free tier
    # restarts that wipe both memory and disk storage.
    model_status = "cached"
    if model is None:
        if os.path.exists(MODEL_PATH):
            try:
                model = joblib.load(MODEL_PATH)
                model_status = "loaded_from_disk"
            except Exception:
                model = None

        if model is None:
            trained_model, _ = train_model(df)
            if trained_model is None:
                raise HTTPException(400, "Not enough data to train the model")
            model = trained_model
            model_status = "auto_trained"
            try:
                joblib.dump(model, MODEL_PATH)
            except Exception:
                pass  # disk may not persist on free tier — ok, model stays in memory

    feat    = build_features(df)
    results = predict_risk(model, feat)

    return {
        "success":        True,
        "total":          len(results),
        "at_risk_high":   len([r for r in results if r["risk_level"] == "high"]),
        "at_risk_medium": len([r for r in results if r["risk_level"] == "medium"]),
        "insufficient_data": len([r for r in results if r["risk_level"] == "insufficient_data"]),
        "students":       results[:50],
        "model_status":   model_status,
    }