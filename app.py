import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

DATA_FILE = "EduPro Online Platform.xlsx"
LEVELS = ["Beginner", "Intermediate", "Advanced"]

st.set_page_config(page_title="EduPro Instructor Performance", page_icon="🎓", layout="wide")


# ---------- Data ----------
@st.cache_data
def load_data():
    teachers = pd.read_excel(DATA_FILE, sheet_name="Teachers")
    courses = pd.read_excel(DATA_FILE, sheet_name="Courses")
    tr = pd.read_excel(DATA_FILE, sheet_name="Transactions")
    # Tiers are fixed on all 60 teachers, so they do not change with filters
    teachers["Tier"] = pd.qcut(teachers.TeacherRating, 3, labels=["Low", "Mid", "High"])
    df = tr.merge(courses, on="CourseID").merge(teachers, on="TeacherID")
    return teachers, courses, df


def teacher_summary(d):
    """One row per teacher. Course stats use unique courses, enrollments use all transactions."""
    enroll = d.groupby("TeacherID").size().rename("Enrollments")
    g = d.drop_duplicates(["TeacherID", "CourseID"]).groupby("TeacherID").CourseRating
    s = pd.DataFrame({"NumCourses": g.count(), "AvgCourseRating": g.mean(), "CRStd": g.std()}).join(enroll)
    s["RCI"] = 1 / (1 + s.CRStd)
    s["EnrollPerCourse"] = s.Enrollments / s.NumCourses
    info = d.drop_duplicates("TeacherID").set_index("TeacherID")[
        ["TeacherName", "Expertise", "Age", "Gender", "YearsOfExperience", "TeacherRating", "Tier"]]
    return info.join(s).reset_index()


def fmt(x, nd=2):
    return "N/A" if x is None or pd.isna(x) else f"{x:.{nd}f}"


teachers, courses, df = load_data()

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
all_exp = sorted(teachers.Expertise.unique())
all_cat = sorted(courses.CourseCategory.unique())
exp_sel = st.sidebar.multiselect("Instructor expertise", all_exp, default=all_exp)
cat_sel = st.sidebar.multiselect("Course category", all_cat, default=all_cat)
lvl_sel = st.sidebar.multiselect("Course level", LEVELS, default=LEVELS)
rating = st.sidebar.slider("Teacher rating range", 0.0, 5.0, (0.0, 5.0), 0.1)

mask = (df.Expertise.isin(exp_sel) & df.CourseCategory.isin(cat_sel)
        & df.CourseLevel.isin(lvl_sel) & df.TeacherRating.between(*rating))
f = df[mask]

st.title("🎓 EduPro: Instructor Performance and Course Quality")
if f.empty:
    st.warning("No data matches these filters. Please widen your selection.")
    st.stop()

tc = teacher_summary(f)
cf = courses[courses.CourseID.isin(f.CourseID.unique())]
st.caption(f"Showing {len(tc)} instructors, {len(cf)} courses, {len(f):,} enrollments")

# ---------- KPIs ----------
kpi_r = np.nan
if len(tc) >= 3 and tc.YearsOfExperience.nunique() > 1 and tc.TeacherRating.nunique() > 1:
    kpi_r = stats.pearsonr(tc.YearsOfExperience, tc.TeacherRating)[0]
med = tc.groupby("Tier", observed=True).Enrollments.median()
eir = med["High"] / med["Low"] if {"High", "Low"} <= set(med.index) and med["Low"] > 0 else np.nan

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Average Teacher Rating", fmt(tc.TeacherRating.mean()), help="Teaching quality benchmark")
c2.metric("Average Course Rating", fmt(cf.CourseRating.mean()), help="Content effectiveness")
c3.metric("Rating Consistency Index", fmt(tc.RCI.mean()),
          help="1 / (1 + std of an instructor's course ratings), averaged. Closer to 1 = more reliable.")
c4.metric("Experience Impact Score", fmt(kpi_r),
          help="Correlation between years of experience and teacher rating.")
c5.metric("Enrollment Influence Ratio", fmt(eir),
          help="Median enrollments of High-rated instructors divided by Low-rated ones. About 1 = no demand advantage.")

# ---------- Modules ----------
t1, t2, t3, t4, t5 = st.tabs(["Leaderboard", "Experience vs Rating", "Course Quality Heatmap",
                              "Expertise Comparison", "Instructor Tiers"])

with t1:
    a, b = st.columns(2)
    sort_by = a.selectbox("Rank by", ["TeacherRating", "AvgCourseRating", "Enrollments", "RCI"])
    n = b.number_input("Instructors to show", min_value=1, max_value=max(len(tc), 2), value=min(10, len(tc)))
    board = tc.sort_values(sort_by, ascending=False).head(int(n))
    cols = ["TeacherName", "Expertise", "YearsOfExperience", "TeacherRating", "Tier",
            "NumCourses", "AvgCourseRating", "Enrollments", "RCI"]
    st.dataframe(board[cols].round(2).reset_index(drop=True))
    fig = px.bar(board, x="TeacherName", y=sort_by, color="Expertise", title=f"Top instructors by {sort_by}")
    st.plotly_chart(fig)

with t2:
    left, right = st.columns(2)
    for col, ycol, title in [(left, "TeacherRating", "Experience vs Teacher Rating"),
                             (right, "AvgCourseRating", "Experience vs Avg Course Rating")]:
        fig = px.scatter(tc, x="YearsOfExperience", y=ycol, color="Expertise", hover_name="TeacherName", title=title)
        if len(tc) >= 3 and tc.YearsOfExperience.nunique() > 1:
            m, b0 = np.polyfit(tc.YearsOfExperience, tc[ycol].fillna(tc[ycol].mean()), 1)
            xs = np.array([tc.YearsOfExperience.min(), tc.YearsOfExperience.max()])
            fig.add_trace(go.Scatter(x=xs, y=m * xs + b0, mode="lines", name="Trend",
                                     line=dict(color="red", dash="dash")))
        col.plotly_chart(fig)
    st.caption("Experience tracks TeacherRating but not course rating. "
               "Association only, not proof of cause.")

with t3:
    pivot = cf.pivot_table(index="CourseCategory", columns="CourseLevel", values="CourseRating", aggfunc="mean")
    pivot = pivot.reindex(columns=[l for l in LEVELS if l in pivot.columns])
    fig = px.imshow(pivot, text_auto=".2f", color_continuous_scale="RdYlGn", aspect="auto",
                    zmin=1, zmax=5, title="Average course rating: category x level")
    st.plotly_chart(fig)
    st.caption("Each cell holds only 0 to 4 courses, so read this as a pattern, not as proof. Empty cells mean no course.")

with t4:
    ex = tc.groupby("Expertise").agg(Teachers=("TeacherID", "count"),
                                     AvgTeacherRating=("TeacherRating", "mean"),
                                     AvgCourseRating=("AvgCourseRating", "mean"),
                                     RCI=("RCI", "mean"), Enrollments=("Enrollments", "sum")).reset_index()
    ex["Gap"] = ex.AvgTeacherRating - ex.AvgCourseRating
    ex = ex.sort_values("AvgTeacherRating", ascending=False)
    long = ex.melt(id_vars="Expertise", value_vars=["AvgTeacherRating", "AvgCourseRating"],
                   var_name="Metric", value_name="Rating")
    fig = px.bar(long, x="Expertise", y="Rating", color="Metric", barmode="group",
                 title="Teacher rating vs course rating by expertise")
    st.plotly_chart(fig)
    st.dataframe(ex.round(2).reset_index(drop=True))
    st.caption("Gap = teacher rating minus course rating. A big positive gap suggests a content problem, "
               "a big negative gap suggests a teaching problem. Expertise areas with 1 or 2 instructors are not reliable.")

with t5:
    tier = tc.groupby("Tier", observed=True).agg(Instructors=("TeacherID", "count"),
                                                 AvgCourseRating=("AvgCourseRating", "mean"),
                                                 MedianEnrollments=("Enrollments", "median"),
                                                 MeanEnrollments=("Enrollments", "mean"),
                                                 TotalEnrollments=("Enrollments", "sum")).reset_index()
    l2, r2 = st.columns(2)
    l2.plotly_chart(px.bar(tier, x="Tier", y="AvgCourseRating", title="Avg course rating by instructor tier"))
    r2.plotly_chart(px.bar(tier, x="Tier", y="MedianEnrollments", title="Median enrollments by instructor tier"))
    st.dataframe(tier.round(2))
    st.caption("Median is used for enrollments because two instructors hold about 61% of all enrollments "
               "and would distort the mean.")
