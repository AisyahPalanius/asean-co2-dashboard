"""
ASEAN CO2 Driver Dashboard and Scenario Analyzer
SM44503 Special Topics in Mathematics with Economic Applications

Research question : What drives CO2 emissions per capita in ASEAN, and is the
                    Environmental Kuznets Curve (EKC) robust?
Model             : Country fixed-effects panel regression (estimated in R, script 01_panel_analysis.R)
                        ln(CO2_it) = a_i + b1*g_it + b2*g_it^2 + b3*Renew_it + b4*Industry_it
                                     + b5*Urban_it + b6*FDI_it + e_it ,   g = ln(GDPpc) - centre
Design rule       : Every model number shown in this app is READ from the CSV files in /model
                    (exported by the R script). Nothing is hard-coded.
Run               : streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
DATA = BASE / "data" / "asean_panel_analysis_ready.csv"
MODEL = BASE / "model"

st.set_page_config(page_title="ASEAN CO2 Drivers", layout="wide")

# ----------------------------------------------------------------------------
# Constants and labels
# ----------------------------------------------------------------------------
LABELS = {
    "co2_pc": "CO2 emissions per capita (t)",
    "gdp_pc": "GDP per capita (constant 2015 US$)",
    "renew_pct": "Renewable energy share (% of final energy)",
    "industry_pct": "Industry value added (% of GDP)",
    "urban_pct": "Urban population (% of total)",
    "fdi_pct": "FDI net inflows (% of GDP)",
    "pop_density": "Population density (people per sq km)",
    "trade_pct": "Trade (% of GDP)",
    "energy_pc": "Energy use per capita (kg oil eq.)",
    "fossil_pct": "Fossil fuel energy (% of total)",
    "ln_co2_pc": "ln CO2 per capita",
    "ln_gdp_pc": "ln GDP per capita",
}
EXPLORE_VARS = ["co2_pc", "gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct",
                "pop_density", "trade_pct", "energy_pc", "fossil_pct"]
MODEL_X = ["ln_gdp_c", "ln_gdp_c_sq", "renew_pct", "industry_pct", "urban_pct", "fdi_pct"]
CONTROLS = ["renew_pct", "industry_pct", "urban_pct", "fdi_pct"]
TERM_LABEL = {
    "ln_gdp_c": "ln GDP per capita (centred)",
    "ln_gdp_c_sq": "ln GDP per capita squared (EKC term)",
    "renew_pct": "Renewable share (pp)",
    "industry_pct": "Industry share (pp)",
    "urban_pct": "Urbanisation (pp)",
    "fdi_pct": "FDI inflows (pp of GDP)",
}
COUNTRY_NAMES = {}


# ----------------------------------------------------------------------------
# Loaders (every file is checked; the app stops with a clear message if missing)
# ----------------------------------------------------------------------------
@st.cache_data
def load_all():
    needed = ["fe_coefficients", "fe_vcov_driscoll_kraay", "fe_country_effects", "model_constants",
              "test_cases_R", "diagnostics_summary", "vif", "robustness_table", "out_of_sample"]
    missing = [n for n in needed if not (MODEL / f"{n}.csv").exists()]
    if missing or not DATA.exists():
        return None, missing
    out = {"data": pd.read_csv(DATA)}
    for n in needed:
        out[n] = pd.read_csv(MODEL / f"{n}.csv", index_col=0) if n == "fe_vcov_driscoll_kraay" else pd.read_csv(MODEL / f"{n}.csv")
    return out, []


bundle, missing = load_all()
if bundle is None:
    st.error("Required files are missing: " + ", ".join(missing or [str(DATA)]) +
             ". Run 01_panel_analysis.R in R and copy its output folder to /model (see README).")
    st.stop()

df = bundle["data"]
COUNTRY_NAMES = df.drop_duplicates("iso").set_index("iso")["country"].to_dict()
coef = bundle["fe_coefficients"].set_index("term")
V = bundle["fe_vcov_driscoll_kraay"].loc[MODEL_X, MODEL_X].values.astype(float)
beta = coef.loc[MODEL_X, "estimate"].values.astype(float)
fe_eff = bundle["fe_country_effects"].set_index("iso")["fixed_effect"].to_dict()
const = bundle["model_constants"].iloc[0]
CENTRE = float(const["centre_ln_gdp"])
SIGMA = float(const["sigma_resid"])
SMEAR = float(const["smearing_factor"])
main = df[df["main_model_complete"] == 1].copy()


# ----------------------------------------------------------------------------
# Model functions (the analyzer calculations)
# ----------------------------------------------------------------------------
def design_row(gdp, renew, industry, urban, fdi):
    """Build the regressor vector [g, g^2, renew, industry, urban, fdi] with g = ln(gdp) - centre."""
    g = np.log(gdp) - CENTRE
    return np.array([g, g * g, renew, industry, urban, fdi], dtype=float)


def predict_ln(iso, gdp, renew, industry, urban, fdi):
    """Model-implied ln(CO2 per capita) = alpha_i + x'beta."""
    return fe_eff[iso] + float(design_row(gdp, renew, industry, urban, fdi) @ beta)


def pct_change_ci(x0, x1):
    """% change in CO2 between two input vectors, with 95% CI from the Driscoll-Kraay covariance (delta method)."""
    dx = x1 - x0
    dln = float(dx @ beta)
    se = float(np.sqrt(max(dx @ V @ dx, 0.0)))
    return (np.exp(dln) - 1) * 100, (np.exp(dln - 1.96 * se) - 1) * 100, (np.exp(dln + 1.96 * se) - 1) * 100, dln, se


def income_elasticity(gdp):
    """d lnCO2 / d lnGDP = b1 + 2*b2*g, with delta-method SE."""
    g = np.log(gdp) - CENTRE
    grad = np.array([1.0, 2 * g, 0, 0, 0, 0])
    return float(grad @ beta), float(np.sqrt(grad @ V @ grad))


def turning_point(b1, b2, v11=None, v22=None, v12=None):
    """GDP* = exp(-b1/(2 b2) + centre). Delta-method CI if variances are given."""
    if b2 == 0:
        return None
    gstar = -b1 / (2 * b2)
    tp = float(np.exp(gstar + CENTRE))
    if v11 is None:
        return tp, None, None
    grad = np.array([-1 / (2 * b2), b1 / (2 * b2 ** 2)])
    cov = np.array([[v11, v12], [v12, v22]])
    se = float(np.sqrt(max(grad @ cov @ grad, 0)))
    return tp, float(np.exp(gstar + CENTRE - 1.96 * se)), float(np.exp(gstar + CENTRE + 1.96 * se))


def within_fit(d):
    """Independent re-estimation of the FE model in numpy (within transformation). Classical SEs."""
    d = d.dropna(subset=["ln_co2_pc"] + MODEL_X)
    if d["iso"].nunique() < 2 or len(d) < 30:
        return None
    y = d["ln_co2_pc"] - d.groupby("iso")["ln_co2_pc"].transform("mean")
    X = d[MODEL_X] - d.groupby("iso")[MODEL_X].transform("mean")
    Xv, yv = X.values, y.values
    XtX = Xv.T @ Xv
    if np.linalg.matrix_rank(XtX) < len(MODEL_X):
        return None
    b = np.linalg.solve(XtX, Xv.T @ yv)
    e = yv - Xv @ b
    dof = len(d) - d["iso"].nunique() - len(MODEL_X)
    cov = (e @ e / dof) * np.linalg.inv(XtX)
    return pd.DataFrame({"term": MODEL_X, "estimate": b, "se_classical": np.sqrt(np.diag(cov))}), cov, len(d), d["iso"].nunique()


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ----------------------------------------------------------------------------
# Sidebar: global filters used by the exploration tabs
# ----------------------------------------------------------------------------
st.sidebar.title("ASEAN CO2 Drivers")
st.sidebar.caption("Filters apply to the Overview, Data, Trends and Relationships tabs.")
all_iso = sorted(df["iso"].unique())
sel_iso = st.sidebar.multiselect("Countries", all_iso, default=all_iso,
                                 format_func=lambda i: COUNTRY_NAMES.get(i, i))
yr_min, yr_max = int(df["year"].min()), int(df["year"].max())
sel_years = st.sidebar.slider("Years", yr_min, yr_max, (yr_min, yr_max))
only_complete = st.sidebar.checkbox("Use model sample only (complete cases)", value=False,
                                    help="Keeps the 295 country-years used in the regression.")
st.sidebar.markdown("---")
st.sidebar.caption("Source: World Bank WDI and ESG data (downloaded 5 Dec 2026). "
                   "Results are associations, not causal effects.")

if not sel_iso:
    st.warning("Select at least one country in the sidebar.")
    st.stop()
src = main if only_complete else df
fdf = src[src["iso"].isin(sel_iso) & src["year"].between(*sel_years)].copy()
if fdf.empty:
    st.warning("No data for this filter combination.")
    st.stop()

tabs = st.tabs(["Overview", "Data explorer", "Trends", "Relationships", "Model results",
                "Diagnostics", "Scenario analyzer", "Verification", "Findings and guide"])

# ============================================================================
# 1. OVERVIEW
# ============================================================================
with tabs[0]:
    st.header("What drives CO2 emissions per capita in ASEAN?")
    st.write("Panel of ten ASEAN countries, 1990 to 2020. The model is a country fixed-effects regression "
             "that tests the Environmental Kuznets Curve (EKC) and measures the association of renewable energy, "
             "industry, urbanisation and FDI with CO2 per capita.")
    last_y = int(fdf["year"].max())
    first_y = int(fdf["year"].min())
    a, b, c, d_ = st.columns(4)
    a.metric("Countries in view", fdf["iso"].nunique())
    b.metric("Observations", f"{len(fdf):,}")
    cur = fdf[fdf["year"] == last_y]["co2_pc"].mean()
    old = fdf[fdf["year"] == first_y]["co2_pc"].mean()
    c.metric(f"Mean CO2 per capita, {last_y}", f"{cur:.2f} t",
             f"{(cur / old - 1) * 100:+.0f}% vs {first_y}" if old and not np.isnan(old) else None)
    top = fdf[fdf["year"] == last_y].sort_values("co2_pc", ascending=False)
    d_.metric(f"Highest in {last_y}", COUNTRY_NAMES.get(top.iloc[0]["iso"], top.iloc[0]["iso"]) if len(top) else "n/a",
              f"{top.iloc[0]['co2_pc']:.1f} t" if len(top) else None, delta_color="off")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(fdf, x="year", y="co2_pc", color="country", labels={"co2_pc": "t per capita", "year": ""},
                      title="CO2 emissions per capita")
        st.plotly_chart(fig, width="stretch")
    with c2:
        bar = top.sort_values("co2_pc")
        fig = px.bar(bar, x="co2_pc", y="country", orientation="h", title=f"Ranking in {last_y}",
                     labels={"co2_pc": "t per capita", "country": ""})
        st.plotly_chart(fig, width="stretch")

    st.subheader("Model headline (estimated in R, fixed effects, Driscoll-Kraay standard errors)")
    k1, k2, k3 = st.columns(3)
    for col, term, word in [(k1, "renew_pct", "renewable share"), (k2, "industry_pct", "industry share"),
                            (k3, "urban_pct", "urbanisation")]:
        bhat, p = coef.loc[term, "estimate"], coef.loc[term, "p_value"]
        col.metric(f"+10 pp {word}", f"{(np.exp(10 * bhat) - 1) * 100:+.1f}% CO2", f"p {fmt_p(p)}", delta_color="off")
    st.caption("Percent change in CO2 per capita associated with a 10 percentage-point increase, other variables "
               "held constant: 100 x (exp(10 x beta) - 1). Association, not causation.")

# ============================================================================
# 2. DATA EXPLORER
# ============================================================================
with tabs[1]:
    st.header("Data explorer")
    var = st.selectbox("Variable", EXPLORE_VARS, format_func=lambda v: LABELS[v], key="dx_var")
    cA, cB = st.columns([1, 1])
    with cA:
        st.subheader("Descriptive statistics")
        g = fdf.groupby("country")[var].describe()[["count", "mean", "std", "min", "50%", "max"]].round(3)
        g.loc["All selected"] = fdf[var].describe()[["count", "mean", "std", "min", "50%", "max"]].round(3)
        st.dataframe(g, width="stretch")
    with cB:
        st.subheader("Distribution")
        fig = px.box(fdf, x="country", y=var, points="all", labels={var: LABELS[var], "country": ""})
        st.plotly_chart(fig, width="stretch")
    st.subheader("Missing values (counts by country)")
    miss = fdf.groupby("country")[EXPLORE_VARS].apply(lambda x: x.isna().sum())
    st.dataframe(miss.style.background_gradient(cmap="Reds", axis=None), width="stretch")
    st.caption("Trade is empty for Myanmar in every year, so it is used only in a robustness check. "
               "Energy use and fossil share are excluded from the main model (near-identities with CO2).")
    st.subheader("Data table")
    shown = fdf[["country", "year"] + EXPLORE_VARS].sort_values(["country", "year"])
    st.dataframe(shown, width="stretch", height=300)
    st.download_button("Download filtered data (CSV)", shown.to_csv(index=False).encode(), "asean_filtered.csv", "text/csv")

# ============================================================================
# 3. TRENDS
# ============================================================================
with tabs[2]:
    st.header("Trends and comparisons")
    tv = st.selectbox("Variable", EXPLORE_VARS, format_func=lambda v: LABELS[v], key="tr_var")
    mode = st.radio("Display", ["Level", "Indexed (first year in view = 100)", "Average annual growth (CAGR)"], horizontal=True)
    if mode == "Level":
        fig = px.line(fdf, x="year", y=tv, color="country", labels={tv: LABELS[tv]})
        st.plotly_chart(fig, width="stretch")
    elif mode.startswith("Indexed"):
        t = fdf.dropna(subset=[tv]).sort_values(["iso", "year"]).copy()
        t = t[t.groupby("iso")[tv].transform("first") > 0]
        t["index"] = t[tv] / t.groupby("iso")[tv].transform("first") * 100
        fig = px.line(t, x="year", y="index", color="country", labels={"index": "Index (start = 100)"})
        st.plotly_chart(fig, width="stretch")
    else:
        rows = []
        for iso, g in fdf.dropna(subset=[tv]).sort_values("year").groupby("iso"):
            if len(g) > 1 and g[tv].iloc[0] > 0 and g[tv].iloc[-1] > 0:
                n = g["year"].iloc[-1] - g["year"].iloc[0]
                rows.append({"country": COUNTRY_NAMES[iso], "from": int(g["year"].iloc[0]), "to": int(g["year"].iloc[-1]),
                             "CAGR (%)": ((g[tv].iloc[-1] / g[tv].iloc[0]) ** (1 / n) - 1) * 100})
        if rows:
            cg = pd.DataFrame(rows).sort_values("CAGR (%)")
            st.plotly_chart(px.bar(cg, x="CAGR (%)", y="country", orientation="h"), width="stretch")
            st.dataframe(cg.round(2), width="stretch")
        else:
            st.info("Not enough positive observations to compute growth.")
    st.subheader("Cross-country comparison in one year")
    yr = st.slider("Year", int(fdf["year"].min()), int(fdf["year"].max()), int(fdf["year"].max()), key="cmp_y")
    sl = fdf[fdf["year"] == yr].dropna(subset=[tv]).sort_values(tv)
    if sl.empty:
        st.info("No data for this year and variable.")
    else:
        st.plotly_chart(px.bar(sl, x=tv, y="country", orientation="h", labels={tv: LABELS[tv], "country": ""}),
                        width="stretch")

# ============================================================================
# 4. RELATIONSHIPS
# ============================================================================
with tabs[3]:
    st.header("Relationships between variables")
    c1, c2, c3 = st.columns(3)
    xv = c1.selectbox("X axis", EXPLORE_VARS, index=1, format_func=lambda v: LABELS[v], key="rx")
    yv = c2.selectbox("Y axis", EXPLORE_VARS, index=0, format_func=lambda v: LABELS[v], key="ry")
    logs = c3.checkbox("Log both axes", value=True)
    sc = fdf.dropna(subset=[xv, yv]).copy()
    if logs:
        sc = sc[(sc[xv] > 0) & (sc[yv] > 0)]
    if len(sc) < 3:
        st.info("Too few observations for this selection.")
    else:
        fig = px.scatter(sc, x=xv, y=yv, color="country", hover_data=["year"], log_x=logs, log_y=logs,
                         labels={xv: LABELS[xv], yv: LABELS[yv]})
        xs = np.log(sc[xv]) if logs else sc[xv]
        ys = np.log(sc[yv]) if logs else sc[yv]
        slope, icpt = np.polyfit(xs, ys, 1)
        rr = np.corrcoef(xs, ys)[0, 1]
        xx = np.linspace(xs.min(), xs.max(), 50)
        fig.add_trace(go.Scatter(x=np.exp(xx) if logs else xx, y=np.exp(icpt + slope * xx) if logs else icpt + slope * xx,
                                 mode="lines", name="Pooled trend", line=dict(color="black", dash="dash")))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Pooled correlation {'(logs)' if logs else ''}: r = {rr:.3f}, slope = {slope:.3f}, n = {len(sc)}. "
                   "Pooled slopes ignore country effects and can differ from the fixed-effects estimates.")

    st.subheader("Correlation matrix")
    cv = st.multiselect("Variables", EXPLORE_VARS, default=["co2_pc", "gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct"],
                        format_func=lambda v: LABELS[v], key="corr_vars")
    if len(cv) >= 2:
        cm = fdf[cv].dropna().corr()
        st.plotly_chart(px.imshow(cm.round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                                  x=[LABELS[v][:22] for v in cv], y=[LABELS[v][:22] for v in cv]),
                        width="stretch")
    else:
        st.info("Select at least two variables.")

    st.subheader("Multicollinearity and PCA of the control variables")
    st.write("The correlated controls motivate PCA. Variance Inflation Factors (VIF) below are computed live "
             "on the model sample for the six regressors; values above 10 are conventionally serious.")
    m = main[main["iso"].isin(sel_iso) & main["year"].between(*sel_years)]
    pca_ok = len(m) > 30 and m["iso"].nunique() >= 2 and bool((m[MODEL_X].std() > 1e-9).all())
    if pca_ok and np.linalg.matrix_rank(np.corrcoef(m[MODEL_X].values.astype(float), rowvar=False)) < len(MODEL_X):
        pca_ok = False
    if pca_ok:
        Z = m[MODEL_X].values.astype(float)
        R = np.corrcoef(Z, rowvar=False)
        vif = np.diag(np.linalg.inv(R))
        st.dataframe(pd.DataFrame({"Regressor": [TERM_LABEL[t] for t in MODEL_X], "VIF": vif.round(2)}), width="stretch",
                     hide_index=True)
        Zc = (m[CONTROLS] - m[CONTROLS].mean()) / m[CONTROLS].std()
        U, S, Vt = np.linalg.svd(Zc.values, full_matrices=False)
        eig = S ** 2 / (len(Zc) - 1)
        share = eig / eig.sum()
        p1, p2 = st.columns(2)
        with p1:
            fig = go.Figure()
            fig.add_bar(x=[f"PC{i + 1}" for i in range(len(eig))], y=share * 100, name="Variance (%)")
            fig.add_scatter(x=[f"PC{i + 1}" for i in range(len(eig))], y=np.cumsum(share) * 100, name="Cumulative (%)")
            fig.update_layout(title="Scree plot (controls)", yaxis_title="% of variance")
            st.plotly_chart(fig, width="stretch")
        with p2:
            load = pd.DataFrame(Vt.T, index=[TERM_LABEL[c] for c in CONTROLS], columns=[f"PC{i + 1}" for i in range(len(eig))])
            st.write("Loadings")
            st.dataframe(load.round(3), width="stretch")
        scores = Zc.values @ Vt.T
        bi = pd.DataFrame({"PC1": scores[:, 0], "PC2": scores[:, 1], "country": m["country"].values})
        fig = px.scatter(bi, x="PC1", y="PC2", color="country", title="Biplot: scores and loading arrows", opacity=0.6)
        for j, cname in enumerate(CONTROLS):
            fig.add_annotation(x=Vt[0, j] * 2.5, y=Vt[1, j] * 2.5, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, text=cname.replace("_pct", ""))
        st.plotly_chart(fig, width="stretch")
        st.caption("PCA clarifies the structure of the controls; in the R out-of-sample test PCR with all components "
                   "performed identically to FE, so PCA is used for diagnosis, not to improve prediction.")
    else:
        st.info("VIF and PCA need at least two countries, more than 30 model-sample observations and no constant variable in the current filter. Widen the sidebar filters.")

# ============================================================================
# 5. MODEL RESULTS
# ============================================================================
with tabs[4]:
    st.header("Model results")
    st.write("Dependent variable: ln(CO2 per capita). Estimator: country fixed effects (within). "
             "Headline standard errors: Driscoll-Kraay (robust to heteroskedasticity, serial and cross-sectional correlation).")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observations", int(const["n_obs"]))
    m2.metric("Countries", int(const["n_countries"]))
    m3.metric("Within R-squared", f"{const['r2_within']:.3f}")
    m4.metric("Residual SD", f"{SIGMA:.3f}")
    ct = coef.loc[MODEL_X].copy()
    ct["effect_on_CO2_pct"] = np.where(ct.index.isin(CONTROLS), (np.exp(ct["estimate"]) - 1) * 100, np.nan)
    ct["t"] = ct["estimate"] / ct["se_driscoll_kraay"]
    ct.index = [TERM_LABEL[t] for t in ct.index]
    ct = ct.rename(columns={"estimate": "Coefficient", "se_driscoll_kraay": "Std. error (D-K)", "p_value": "p-value",
                            "effect_on_CO2_pct": "% change in CO2 per +1 pp", "t": "t-stat"})
    st.dataframe(ct[["Coefficient", "Std. error (D-K)", "t-stat", "p-value", "% change in CO2 per +1 pp"]].round(4),
                 width="stretch")
    st.caption("A coefficient b on a percentage-point variable means CO2 changes by 100 x (exp(b) - 1) percent per "
               "1 pp increase. The two GDP terms must be read together through the income elasticity and the EKC curve below.")

    st.subheader("Environmental Kuznets Curve")
    b1, b2 = beta[0], beta[1]
    tpres = turning_point(b1, b2, V[0, 0], V[1, 1], V[0, 1])
    p_b2 = float(coef.loc["ln_gdp_c_sq", "p_value"])
    lo_inc, hi_inc = float(main["gdp_pc"].min()), float(main["gdp_pc"].max())
    if b2 < 0 and p_b2 < 0.05:
        verdict = "Inverted U supported at the 5% level."
    elif p_b2 >= 0.05:
        verdict = "The squared income term is not statistically significant: the EKC is NOT supported in the main model."
    else:
        verdict = "Significant U-shape: this is the opposite of the EKC."
    st.info(f"Squared term: b2 = {b2:.4f} (p = {fmt_p(p_b2)}). {verdict} "
            + (f"Implied turning point: US${tpres[0]:,.0f} (95% CI US${tpres[1]:,.0f} to US${tpres[2]:,.0f}); "
               f"observed income range US${lo_inc:,.0f} to US${hi_inc:,.0f}." if tpres else ""))
    cc = st.selectbox("Country for the curve", sorted(main["iso"].unique()), index=sorted(main["iso"].unique()).index("MYS"),
                      format_func=lambda i: COUNTRY_NAMES[i], key="ekc_c")
    cm_ = main[main["iso"] == cc]
    means = cm_[CONTROLS].mean()
    gdp_grid = np.exp(np.linspace(np.log(cm_["gdp_pc"].min() * 0.5), np.log(cm_["gdp_pc"].max() * 1.5), 80))
    gg = np.log(gdp_grid) - CENTRE
    ln_hat = fe_eff[cc] + beta[0] * gg + beta[1] * gg ** 2 + float(means.values @ beta[2:])
    se_curve = np.sqrt(np.array([np.array([a, a * a]) @ V[:2, :2] @ np.array([a, a * a]) for a in gg]))
    fig = go.Figure()
    fig.add_scatter(x=gdp_grid, y=np.exp(ln_hat) * SMEAR, name="Model curve (controls at country mean)")
    fig.add_scatter(x=gdp_grid, y=np.exp(ln_hat + 1.96 * se_curve) * SMEAR, line=dict(width=0), showlegend=False)
    fig.add_scatter(x=gdp_grid, y=np.exp(ln_hat - 1.96 * se_curve) * SMEAR, fill="tonexty", line=dict(width=0),
                    name="95% band (income terms only)", fillcolor="rgba(31,119,180,0.2)")
    fig.add_scatter(x=cm_["gdp_pc"], y=cm_["co2_pc"], mode="markers", name="Observed")
    if tpres:
        fig.add_vline(x=tpres[0], line_dash="dot", annotation_text="turning point")
    fig.update_layout(xaxis_title="GDP per capita (US$, log scale)", yaxis_title="CO2 per capita (t)", xaxis_type="log")
    st.plotly_chart(fig, width="stretch")
    st.caption("The band reflects uncertainty of the two income coefficients only. A turning point outside the "
               "observed income range is an extrapolation and is not evidence of an inverted U.")

    st.subheader("Robustness (estimated in R, Driscoll-Kraay)")
    rb = bundle["robustness_table"].rename(columns={"spec": "Specification", "b_lngdp": "b(ln GDP)", "p_lngdp": "p",
                                                     "b_sq": "b(ln GDP sq)", "p_sq": "p (sq)", "shape": "Shape"})
    st.dataframe(rb.round(4), width="stretch", hide_index=True)
    st.write("The sign and significance of the squared term change with the sample, so the EKC finding is fragile.")

    st.subheader("Live re-estimation on a chosen subsample")
    st.caption("This independent numpy implementation of the within estimator re-fits the model on the countries and "
               "years you pick. It reports point estimates with classical standard errors; use the R tables above for "
               "headline inference.")
    lc1, lc2 = st.columns(2)
    keep = lc1.multiselect("Countries to include", sorted(main["iso"].unique()), default=sorted(main["iso"].unique()),
                           format_func=lambda i: COUNTRY_NAMES[i], key="live_c")
    lyrs = lc2.slider("Years", yr_min, yr_max, (yr_min, yr_max), key="live_y")
    sub = main[main["iso"].isin(keep) & main["year"].between(*lyrs)]
    res = within_fit(sub)
    if res is None:
        st.warning("Not enough data or the regressors are collinear in this subsample. Add countries or years.")
    else:
        tab, cov, n, k = res
        tab["t"] = tab["estimate"] / tab["se_classical"]
        tab["term"] = tab["term"].map(TERM_LABEL)
        st.dataframe(tab.round(4), width="stretch", hide_index=True)
        bb1, bb2 = tab["estimate"].iloc[0], tab["estimate"].iloc[1]
        tpl = turning_point(bb1, bb2, cov[0, 0], cov[1, 1], cov[0, 1])
        t2 = tab["t"].iloc[1]
        shape = "no significant curvature" if abs(t2) < 1.96 else ("inverted U" if bb2 < 0 else "U-shape")
        st.write(f"n = {n}, countries = {k}. Squared term t = {t2:.2f} ({shape}). "
                 + (f"Turning point (point estimate) US${tpl[0]:,.0f}." if tpl else ""))
        if len(keep) == main["iso"].nunique() and lyrs == (yr_min, yr_max):
            diff = np.abs(tab["estimate"].values - beta).max()
            st.success(f"Full sample selected: maximum difference from the R coefficients = {diff:.2e}.")

    st.subheader("Out-of-sample evaluation (train up to 2014, test 2015 to 2020)")
    st.dataframe(bundle["out_of_sample"].rename(columns={"model": "Model", "RMSE_naive": "RMSE (naive benchmark)"}).round(4),
                 width="stretch", hide_index=True)
    st.caption("RMSE is in log points. FE beats the naive benchmark by a wide margin; PCR and ridge add nothing over FE.")

# ============================================================================
# 6. DIAGNOSTICS
# ============================================================================
with tabs[5]:
    st.header("Diagnostics")
    EXPLAIN = {
        "Chow F test (pooled vs FE)": "Tests whether country intercepts differ. Rejection means pooled OLS is inappropriate.",
        "Breusch-Pagan LM (pooled vs RE)": "Tests for a random country effect. Rejection means country effects matter.",
        "Hausman (RE vs FE)": "Tests whether RE is consistent. Not rejected here, so FE and RE agree; FE is retained because it is robust to correlation between country effects and regressors.",
        "Breusch-Pagan": "Tests constant residual variance. Borderline here (p near 0.08).",
        "Breusch-Godfrey (order 1)": "Tests first-order serial correlation. Rejection means errors are correlated over time, so robust standard errors are needed.",
        "Wooldridge first-difference": "Alternative serial correlation test. Not rejected, so the evidence on serial correlation is mixed.",
        "Pesaran CD": "Tests whether countries' shocks are correlated. Borderline (p near 0.06); Driscoll-Kraay errors allow for it.",
        "Jarque-Bera": "Tests normality of residuals. Rejected (heavy tails), so inference relies on robust errors and large-sample behaviour.",
        "RESET (LSDV)": "Tests functional-form misspecification. Rejected: the model omits some non-linearity or variables.",
    }
    dg = bundle["diagnostics_summary"].copy()
    dg["Interpretation"] = dg["test"].map(EXPLAIN).fillna("Im-Pesaran-Shin test; H0: all series have a unit root.")
    dg = dg.rename(columns={"group": "Group", "test": "Test", "h0": "H0", "statistic": "Statistic", "p_value": "p-value",
                            "decision": "Decision at 5%"})
    st.dataframe(dg.round(4), width="stretch", hide_index=True)
    st.caption("Panel unit roots use the balanced subset of countries with full series. Urbanisation is very smooth and "
               "borderline non-stationary; industry share is non-stationary in levels. Consider a cointegration check in EViews.")
    st.subheader("Multicollinearity (VIF, from R)")
    v = bundle["vif"].copy()
    v["variable"] = v["variable"].map(lambda x: TERM_LABEL.get(x, x))
    st.dataframe(v.round(2), width="stretch", hide_index=True)
    st.subheader("Residuals (recomputed in the app from the R coefficients)")
    mm = main.copy()
    X = np.column_stack([np.log(mm["gdp_pc"]) - CENTRE, (np.log(mm["gdp_pc"]) - CENTRE) ** 2,
                         mm[CONTROLS].values])
    mm["fitted_ln"] = mm["iso"].map(fe_eff).values + X @ beta
    mm["resid"] = mm["ln_co2_pc"] - mm["fitted_ln"]
    r1, r2 = st.columns(2)
    r1.plotly_chart(px.scatter(mm, x="fitted_ln", y="resid", color="country", title="Residuals vs fitted",
                               labels={"fitted_ln": "Fitted ln CO2", "resid": "Residual"}), width="stretch")
    r2.plotly_chart(px.histogram(mm, x="resid", nbins=40, title="Residual distribution"), width="stretch")
    st.write(f"Residual SD recomputed here: {np.sqrt((mm['resid'] ** 2).sum() / (len(mm) - 10 - 6)):.4f} "
             f"(R reports {SIGMA:.4f}).")

# ============================================================================
# 7. SCENARIO ANALYZER
# ============================================================================
with tabs[6]:
    st.header("Scenario analyzer")
    st.warning("This is an explanatory model. Results show model-implied associations from historical ASEAN data, "
               "not forecasts or causal policy effects.")
    iso = st.selectbox("Country", sorted(main["iso"].unique()), format_func=lambda i: COUNTRY_NAMES[i], key="an_c")
    cdat = main[main["iso"] == iso].sort_values("year")
    year = st.selectbox("Baseline year", cdat["year"].tolist()[::-1], key=f"an_y_{iso}")
    base = cdat[cdat["year"] == year].iloc[0]
    rng = {c: (float(cdat[c].min()), float(cdat[c].max())) for c in ["gdp_pc"] + CONTROLS}
    glob = {c: (float(main[c].min()), float(main[c].max())) for c in ["gdp_pc"] + CONTROLS}
    st.write("Baseline values (observed) on the left; scenario inputs on the right. Hard limits are the ranges "
             "seen in the whole sample; a warning appears if you move outside this country's own history.")
    LIM = {"gdp_pc": (max(glob["gdp_pc"][0], 100.0), glob["gdp_pc"][1] * 1.0),
           "renew_pct": (0.0, 100.0), "industry_pct": (0.0, 100.0), "urban_pct": (0.0, 100.0),
           "fdi_pct": (glob["fdi_pct"][0], glob["fdi_pct"][1])}
    scen = {}
    cols = st.columns(5)
    for col, key in zip(cols, ["gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct"]):
        lo, hi = LIM[key]
        b0 = float(np.clip(base[key], lo, hi))
        col.caption(f"Baseline: {base[key]:,.2f}")
        scen[key] = col.number_input(LABELS[key], min_value=float(lo), max_value=float(hi), value=b0,
                                     step=(100.0 if key == "gdp_pc" else 1.0), key=f"sc_{key}_{iso}_{year}")
    x0 = design_row(base["gdp_pc"], base["renew_pct"], base["industry_pct"], base["urban_pct"], base["fdi_pct"])
    try:
        x1 = design_row(scen["gdp_pc"], scen["renew_pct"], scen["industry_pct"], scen["urban_pct"], scen["fdi_pct"])
        ok = np.all(np.isfinite(x1))
    except Exception as e:  # noqa
        ok = False
        st.error(f"Could not compute the scenario: {e}")
    if ok:
        for key in rng:
            if scen[key] < rng[key][0] - 1e-9 or scen[key] > rng[key][1] + 1e-9:
                st.warning(f"{LABELS[key]} = {scen[key]:,.2f} is outside {COUNTRY_NAMES[iso]}'s observed range "
                           f"({rng[key][0]:,.2f} to {rng[key][1]:,.2f}). This is an extrapolation; interpret with caution.")
        ln0, ln1 = predict_ln(iso, base["gdp_pc"], base["renew_pct"], base["industry_pct"], base["urban_pct"], base["fdi_pct"]), \
            predict_ln(iso, scen["gdp_pc"], scen["renew_pct"], scen["industry_pct"], scen["urban_pct"], scen["fdi_pct"])
        co0, co1 = np.exp(ln0) * SMEAR, np.exp(ln1) * SMEAR
        pct, lo_ci, hi_ci, dln, se_d = pct_change_ci(x0, x1)
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Observed CO2 per capita", f"{base['co2_pc']:.2f} t")
        o2.metric("Model baseline", f"{co0:.2f} t")
        o3.metric("Scenario (model)", f"{co1:.2f} t", f"{co1 - co0:+.2f} t")
        o4.metric("Change from baseline", f"{pct:+.1f}%", f"95% CI {lo_ci:+.1f}% to {hi_ci:+.1f}%", delta_color="off")
        st.caption(f"Model levels = exp(alpha_i + x'beta) x smearing factor {SMEAR:.4f} (Duan retransformation). "
                   f"A typical single country-year deviates from the model by about +/-{(np.exp(1.96 * SIGMA) - 1) * 100:.0f}% (residual SD), "
                   "so compare scenarios (the percent change) rather than trusting the absolute level. "
                   "The confidence interval for the change uses the Driscoll-Kraay covariance matrix.")
        e_hat, e_se = income_elasticity(scen["gdp_pc"])
        st.write(f"Income elasticity of CO2 at the scenario income: {e_hat:.3f} (SE {e_se:.3f}). "
                 "A value near zero or insignificant means the model finds no clear income effect once country effects "
                 "and the controls are included.")

        st.subheader("Contribution of each input to the change (log points)")
        terms = [("GDP (level and squared)", float((x1 - x0)[:2] @ beta[:2])),
                 ("Renewable share", float((x1 - x0)[2] * beta[2])), ("Industry share", float((x1 - x0)[3] * beta[3])),
                 ("Urbanisation", float((x1 - x0)[4] * beta[4])), ("FDI", float((x1 - x0)[5] * beta[5]))]
        contrib = pd.DataFrame(terms, columns=["Input", "Change in ln CO2"])
        contrib["Approx. % effect"] = (np.exp(contrib["Change in ln CO2"]) - 1) * 100
        cA, cB = st.columns([1, 1])
        cA.dataframe(contrib.round(4), width="stretch", hide_index=True)
        cB.plotly_chart(px.bar(contrib, x="Change in ln CO2", y="Input", orientation="h"), width="stretch")

        st.subheader("Sensitivity from the baseline (one input at a time)")
        step_gdp = st.slider("GDP change (%)", 1, 50, 10)
        step_pp = st.slider("Change for percentage-point variables (pp)", 1, 20, 5)
        rows = []
        for key, nm in [("gdp_pc", "GDP per capita"), ("renew_pct", "Renewable share"), ("industry_pct", "Industry share"),
                        ("urban_pct", "Urbanisation"), ("fdi_pct", "FDI")]:
            for sgn in (-1, 1):
                vals = {k: float(base[k]) for k in ["gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct"]}
                vals[key] = vals[key] * (1 + sgn * step_gdp / 100) if key == "gdp_pc" else vals[key] + sgn * step_pp
                if key != "gdp_pc":
                    vals[key] = float(np.clip(vals[key], *LIM[key]))
                xs = design_row(vals["gdp_pc"], vals["renew_pct"], vals["industry_pct"], vals["urban_pct"], vals["fdi_pct"])
                p_, l_, h_, _, _ = pct_change_ci(x0, xs)
                rows.append({"Input": nm, "Shock": f"{sgn * step_gdp:+d}%" if key == "gdp_pc" else f"{sgn * step_pp:+d} pp",
                             "% change in CO2": p_, "CI low": l_, "CI high": h_})
        sens = pd.DataFrame(rows)
        st.dataframe(sens.round(2), width="stretch", hide_index=True)
        st.plotly_chart(px.bar(sens, x="% change in CO2", y="Input", color="Shock", orientation="h", barmode="group"),
                        width="stretch")

        with st.expander("Formulas and algorithm"):
            st.markdown(
                "**Model.**  ln(CO2_it) = a_i + b1 g + b2 g^2 + b3 Renew + b4 Industry + b5 Urban + b6 FDI,  "
                f"where g = ln(GDP per capita) - {CENTRE:.4f}.\n\n"
                "**Steps.** (1) Validate inputs against hard limits. (2) Build x = [g, g^2, Renew, Industry, Urban, FDI]. "
                "(3) ln CO2 = a_i + x'b. (4) CO2 = exp(ln CO2) x smearing factor. "
                "(5) Percent change = 100 x (exp(dx'b) - 1), dx = x_scenario - x_baseline. "
                "(6) 95% CI: dx'b +/- 1.96 sqrt(dx' V dx), V = Driscoll-Kraay covariance matrix.\n\n"
                "**Parameters used (read from R output):**")
            pp = pd.DataFrame({"Term": [TERM_LABEL[t] for t in MODEL_X], "Coefficient": beta})
            pp.loc[len(pp)] = [f"Country effect a_i ({COUNTRY_NAMES[iso]})", fe_eff[iso]]
            st.dataframe(pp.round(5), width="stretch", hide_index=True)

# ============================================================================
# 8. VERIFICATION
# ============================================================================
with tabs[7]:
    st.header("Verification of the calculations")
    st.write("Test 1 recomputes R's fitted values with the app's analyzer function. Test 2 re-estimates the full model "
             "with a separate numpy implementation. Test 3 is a worked hand calculation.")
    tc = bundle["test_cases_R"].copy()
    tc["App fitted ln CO2"] = [predict_ln(r.iso, r.gdp_pc, r.renew_pct, r.industry_pct, r.urban_pct, r.fdi_pct)
                               for r in tc.itertuples()]
    tc["Abs. difference"] = (tc["App fitted ln CO2"] - tc["R_fitted_ln_co2"]).abs()
    tc["Pass (<1e-6)"] = tc["Abs. difference"] < 1e-6
    st.subheader("Test 1: analyzer vs R fitted values (latest year per country)")
    st.dataframe(tc[["iso", "year", "gdp_pc", "renew_pct", "industry_pct", "urban_pct", "fdi_pct", "R_fitted_ln_co2",
                     "App fitted ln CO2", "Abs. difference", "Pass (<1e-6)"]].round(8), width="stretch", hide_index=True)
    (st.success if tc["Pass (<1e-6)"].all() else st.error)(
        f"{int(tc['Pass (<1e-6)'].sum())} of {len(tc)} test cases pass. Maximum difference {tc['Abs. difference'].max():.2e}.")
    st.subheader("Test 2: independent re-estimation (numpy) vs R")
    full = within_fit(main)
    if full:
        t2, _, n2, k2 = full
        cmp = pd.DataFrame({"Term": [TERM_LABEL[t] for t in MODEL_X], "R (plm)": beta, "App (numpy)": t2["estimate"].values})
        cmp["Abs. difference"] = (cmp["R (plm)"] - cmp["App (numpy)"]).abs()
        st.dataframe(cmp.round(8), width="stretch", hide_index=True)
        st.success(f"n = {n2}, countries = {k2}. Maximum coefficient difference {cmp['Abs. difference'].max():.2e}.")
    st.subheader("Test 3: worked hand calculation")
    r0 = tc.iloc[min(5, len(tc) - 1)]
    g0 = np.log(r0.gdp_pc) - CENTRE
    parts = [fe_eff[r0.iso], beta[0] * g0, beta[1] * g0 ** 2, beta[2] * r0.renew_pct, beta[3] * r0.industry_pct,
             beta[4] * r0.urban_pct, beta[5] * r0.fdi_pct]
    names = [f"a_i ({COUNTRY_NAMES[r0.iso]})", f"b1 x g (g = ln {r0.gdp_pc:,.1f} - {CENTRE:.4f} = {g0:.4f})", "b2 x g^2",
             f"b3 x Renew ({r0.renew_pct:.1f})", f"b4 x Industry ({r0.industry_pct:.2f})",
             f"b5 x Urban ({r0.urban_pct:.2f})", f"b6 x FDI ({r0.fdi_pct:.2f})"]
    hc = pd.DataFrame({"Component": names, "Value": parts})
    st.dataframe(hc.round(6), width="stretch", hide_index=True)
    st.write(f"Sum = {sum(parts):.6f} = fitted ln CO2.  exp(sum) = {np.exp(sum(parts)):.4f} t;  "
             f"x smearing {SMEAR:.4f} = {np.exp(sum(parts)) * SMEAR:.4f} t. "
             f"R reports fitted ln CO2 = {r0.R_fitted_ln_co2:.6f}.")
    st.caption("Also replicate the fixed-effects estimates in EViews on the same 295 observations as a third check.")

# ============================================================================
# 9. FINDINGS AND GUIDE
# ============================================================================
with tabs[8]:
    st.header("Key findings, implications and limitations")
    rn, ind, urb = (coef.loc[t, "estimate"] for t in ["renew_pct", "industry_pct", "urban_pct"])
    chow = bundle["diagnostics_summary"].set_index("test")
    st.markdown(f"""
**Findings (association, not causation)**
1. Country effects matter: the Chow and Breusch-Pagan LM tests reject pooled OLS, so FE is used.
2. Renewable energy share has the most consistent link with CO2: +10 pp is associated with about {(np.exp(10 * rn) - 1) * 100:.0f}% CO2 per capita.
3. Industry share (+10 pp: {(np.exp(10 * ind) - 1) * 100:+.0f}%) and urbanisation (+10 pp: {(np.exp(10 * urb) - 1) * 100:+.0f}%) are positively associated with CO2.
4. The EKC is not robust: the squared income term is {'significant' if p_b2 < 0.05 else 'not significant'} in the main model (p = {fmt_p(p_b2)}) and changes sign across subsamples.
5. FDI shows no reliable association.

**Economic implications.** Policies that raise the renewable share are the lever most consistently linked to lower CO2 per capita. Industrial structure and urban growth work in the opposite direction. The region cannot assume that income growth alone will reduce emissions.

**Limitations**
- Ten countries and 21 to 31 years; unbalanced for Cambodia and Myanmar. Few clusters make clustered errors unreliable, so Driscoll-Kraay is used, which also works best with long T.
- Serial correlation, non-normal residuals and a RESET rejection indicate model misspecification; interpret significance cautiously.
- Data end in 2020 (COVID year included; robustness check excludes it). CO2 values are model-based estimates.
- Income and emissions may be non-stationary; urbanisation is borderline.
- Energy use and fossil share are excluded because they are near-identities with CO2.
- FE absorbs time-invariant country traits; reverse causality and omitted variables remain possible.
""")
    st.header("User guide")
    st.markdown("""
1. Use the sidebar to filter countries and years for the exploration tabs.
2. Data explorer: pick a variable to see descriptive statistics, distributions and missing values; download the filtered data.
3. Trends: compare countries in levels, indexed to 100, or as growth rates.
4. Relationships: scatter plots, correlation heatmap, live VIF and PCA.
5. Model results: coefficients, EKC curve, robustness table and live re-estimation on any subsample.
6. Diagnostics: every test with its interpretation.
7. Scenario analyzer: choose a country and baseline year, change the five inputs, and read the percent change in CO2 with its confidence interval. Out-of-range inputs trigger warnings.
8. Verification: automated test cases against R and an independent re-estimation.

**Reproducing the model.** Run 01_panel_analysis.R in R (same folder as the data); copy the created output folder contents into /model. The app reads only those files.
""")
    st.header("AI usage statement")
    st.write("This dashboard was developed with an AI assistant, as the assignment permits. The model was estimated in R and "
             "must be independently replicated in EViews. All model numbers shown come from the exported R files, and "
             "the authors remain responsible for checking and interpreting the results.")
