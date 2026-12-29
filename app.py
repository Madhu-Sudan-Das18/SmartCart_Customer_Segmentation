"""
SmartCart — Single-Page Customer Segmentation & Marketing Strategy Dashboard
Top KPI boxes removed; Step 1 Clustering Model (Choose K) & charts kept.
"""
import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend import (
    preprocess, engineer_features, get_clean_features,
    fit_clusters, evaluate_k, predict_cluster,
    name_cluster, get_marketing_strategy,
    CLUSTER_COLORS, NUMERIC_FEATURES,
)

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="SmartCart | Segmentation & Marketing",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# Custom CSS
# --------------------------------------------------
st.markdown("""
<style>
    .stApp { background: #f7f9fc; }

    .hero {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.4rem 2rem; border-radius: 18px; color: white;
        margin-bottom: 1.8rem;
        box-shadow: 0 14px 34px rgba(102,126,234,0.35);
    }
    .hero h1 { font-size: 2.3rem; margin: 0; font-weight: 800; letter-spacing: -0.5px; }
    .hero p  { font-size: 1.05rem; opacity: 0.92; margin-top: 0.5rem; }

    .segment-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 18px rgba(0,0,0,0.06);
        margin-bottom: 1.2rem;
        border-top: 5px solid #667eea;
        transition: transform 0.2s ease;
    }
    .segment-card:hover { transform: translateY(-3px); }
    .segment-title { font-size: 1.25rem; font-weight: 800; color: #1f2937; margin-bottom: 0.45rem; }
    .segment-desc  { color: #4b5563; font-size: 0.92rem; line-height: 1.55; }

    .tag {
        display: inline-block;
        padding: 0.2rem 0.68rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        margin: 0.18rem 0.2rem 0 0;
        background: #eef2ff; color: #4338ca;
    }

    .marketing-box {
        background: #f8faff;
        border: 1px solid #e0e7ff;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-top: 1rem;
    }
    .marketing-heading {
        font-weight: 700; color: #3730a3; font-size: 0.95rem;
        margin-bottom: 0.45rem;
    }
    .marketing-box ul { margin: 0.25rem 0 0.4rem 1.1rem; padding: 0; }
    .marketing-box li { color: #374151; font-size: 0.9rem; margin-bottom: 0.28rem; }
    .strategy-pill {
        display: inline-block;
        background: #e0e7ff;
        color: #3730a3;
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.25rem 0.3rem 0 0;
    }

    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white; border: none; border-radius: 10px;
        padding: 0.6rem 1.5rem; font-weight: 600;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
        border-right: 1px solid #e5e7eb;
    }

    .section-title {
        font-size: 1.4rem; font-weight: 800; color: #1f2937;
        margin: 1.2rem 0 1rem 0;
        padding-left: 0.75rem;
        border-left: 5px solid #667eea;
    }

    .locked-box {
        background: #ffffff;
        border: 2px dashed #c7d2fe;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: #4b5563;
        margin: 1rem 0;
    }

    .footer {
        text-align: center; color: #9ca3af; font-size: 0.82rem;
        padding: 2rem 0 1rem 0; margin-top: 3rem;
        border-top: 1px solid #e5e7eb;
    }
</style>
""", unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def show_plot(fig):
    st.plotly_chart(fig, use_container_width=True)


def render_segment_card(cluster_id, stats, plan, count, pct, highlight_label=None):
    color = CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]
    campaigns_html = "".join([f"<li>{c}</li>" for c in plan['campaigns']])
    dynamic_html = "".join([f"<li>{d}</li>" for d in plan['dynamic_tips']]) if plan['dynamic_tips'] else ""
    badge = f'<span class="tag" style="background:#dcfce7;color:#166534;">{highlight_label}</span>' if highlight_label else ""

    st.markdown(f"""
    <div class="segment-card" style="border-top-color: {color};">
        <div class="segment-title">{plan['segment']} &nbsp;·&nbsp; Cluster {cluster_id} {badge}</div>
        <div class="segment-desc">
            <span class="tag">👥 {count:,} customers ({pct:.1f}%)</span>
            <span class="tag">💰 Income ${stats['Income']:,.0f}</span>
            <span class="tag">🛍️ Spending ${stats['Total_Spending']:,.0f}</span>
            <span class="tag">🎂 Age {stats['Age']:.0f}</span>
            <span class="tag">👶 Children {stats['Total_Children']:.1f}</span>
            <span class="tag">📅 Tenure {stats['Customer_Tenure_days']:.0f}d</span>
            <span class="tag">🕒 Recency {stats['Recency']:.0f}d</span>
            <span class="tag">🌐 Web Visits/mo {stats['NumWebVisitsMonth']:.1f}</span>
            <span class="tag">🛒 Store Purch {stats['NumStorePurchases']:.1f}</span>
            <span class="tag">💻 Web Purch {stats['NumWebPurchases']:.1f}</span>
        </div>
        <div class="marketing-box">
            <div class="marketing-heading">🎯 Marketing Objective</div>
            <div style="color:#374151; font-size:0.92rem; margin-bottom:0.5rem;">{plan['objective']}</div>
            <div class="marketing-heading">📢 Recommended Campaigns</div>
            <ul>{campaigns_html}</ul>
            {f'<div class="marketing-heading">⚡ Behavioural Triggers</div><ul>{dynamic_html}</ul>' if dynamic_html else ''}
            <div style="margin-top:0.6rem;">
                <span class="strategy-pill">📡 Channels: {plan['channels']}</span>
                <span class="strategy-pill">🎁 Offer: {plan['offer']}</span>
                <span class="strategy-pill">📈 KPI: {plan['kpi']}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# Session state & auto-load CSV
# --------------------------------------------------
for key, default in [
    ('df_raw', None), ('df_feat', None), ('df_clean', None),
    ('artifacts', None), ('file_key', None), ('k', 4),
    ('eval_cache', None),
    ('prediction_done', False),
    ('predicted_cluster', None),
    ('predicted_input', None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

CSV_PATH = "smartcart_customers.csv"
if st.session_state.df_raw is None and os.path.exists(CSV_PATH):
    df_raw = pd.read_csv(CSV_PATH)
    df_proc = preprocess(df_raw)
    df_feat = engineer_features(df_proc)
    st.session_state.df_raw = df_raw
    st.session_state.df_feat = df_feat
    st.session_state.df_clean = get_clean_features(df_feat)
    st.session_state.file_key = "auto_loaded"


# --------------------------------------------------
# Minimal Sidebar
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 🛒 SmartCart")
    st.markdown("*Customer Segmentation & Marketing*")
    st.markdown("---")

    uploaded = st.file_uploader("📁 Upload customers CSV", type=["csv"])

    if uploaded is not None:
        file_key = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.file_key != file_key:
            with st.spinner("Processing data..."):
                df_raw = pd.read_csv(uploaded)
                df_proc = preprocess(df_raw)
                df_feat = engineer_features(df_proc)
                df_clean = get_clean_features(df_feat)

                st.session_state.df_raw = df_raw
                st.session_state.df_feat = df_feat
                st.session_state.df_clean = df_clean
                st.session_state.file_key = file_key
                st.session_state.artifacts = None
                st.session_state.eval_cache = None
                st.session_state.prediction_done = False
                st.session_state.predicted_cluster = None
                st.session_state.predicted_input = None
            st.success("Data loaded ✅")

    st.markdown("---")
    if st.session_state.df_raw is not None:
        st.markdown("### 📌 Dataset Info")
        st.caption(f"Rows: **{st.session_state.df_raw.shape[0]:,}**")
        st.caption(f"Raw columns: **{st.session_state.df_raw.shape[1]}**")
        st.caption(f"Cleaned features: **{st.session_state.df_clean.shape[1]}**")
    st.caption("Single-Page Dashboard • Unsupervised Learning")


# --------------------------------------------------
# Fallback if no data
# --------------------------------------------------
if st.session_state.df_raw is None:
    hero("🛒 SmartCart", "Customer Segmentation & Marketing Strategy Dashboard")
    st.info("👈 Upload `smartcart_customers.csv` in the sidebar to begin.")
    st.stop()

df_raw = st.session_state.df_raw
df_feat = st.session_state.df_feat
df_clean = st.session_state.df_clean


# ==================================================================
# TOP HERO (KPI boxes removed)
# ==================================================================
hero(
    "🛒 SmartCart — Customer Segmentation & Marketing Dashboard",
    "Unsupervised Learning (K-Means + PCA) · Feature Engineering · Tailored Marketing Playbooks"
)


# ==================================================================
# STEP 1: CLUSTERING MODEL (CHOOSE K + CHARTS)
# ==================================================================
section("🎯 Step 1: Clustering Model (Choose K)")

ctrl_col, info_col = st.columns([1, 2])
with ctrl_col:
    k = st.slider("Number of Clusters (K)", 2, 10, value=st.session_state.k)
    st.session_state.k = k

if st.session_state.artifacts is None or st.session_state.artifacts.get('k') != k:
    with st.spinner(f"Fitting K-Means (k={k}) & PCA..."):
        st.session_state.artifacts = fit_clusters(df_clean, k=k)
    st.session_state.prediction_done = False
    st.session_state.predicted_cluster = None
    st.session_state.predicted_input = None

artifacts = st.session_state.artifacts
labels = artifacts['labels']

with info_col:
    st.info(
        f"Model fitted with **K = {k}** clusters across **{len(NUMERIC_FEATURES)} numeric + encoded features**. "
        "Changing K resets the prediction so marketing playbooks stay aligned with the current clusters."
    )

if st.session_state.eval_cache is None:
    with st.spinner("Computing Elbow & Silhouette curves..."):
        st.session_state.eval_cache = evaluate_k(df_clean)
k_vals, inertias, sils = st.session_state.eval_cache

col_elbow, col_pca = st.columns(2)

with col_elbow:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=k_vals, y=inertias, mode="lines+markers",
                   name="Inertia (Elbow)", line=dict(color="#667eea", width=3)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=k_vals, y=sils, mode="lines+markers",
                   name="Silhouette Score", line=dict(color="#f5576c", width=3)),
        secondary_y=True,
    )
    fig.add_vline(x=k, line_dash="dash", line_color="#43e97b",
                  annotation_text=f"k={k}", annotation_position="top")
    fig.update_xaxes(title_text="K")
    fig.update_yaxes(title_text="Inertia", secondary_y=False)
    fig.update_yaxes(title_text="Silhouette", secondary_y=True)
    fig.update_layout(
        title="Elbow & Silhouette Analysis",
        template="plotly_white", height=380,
        margin=dict(t=45, b=20, l=10, r=10),
    )
    show_plot(fig)

with col_pca:
    pca_df = pd.DataFrame(artifacts['X_pca'], columns=["PC1", "PC2"])
    pca_df['Cluster'] = [f"Cluster {c}" for c in labels]
    pca_df['Spending'] = df_clean['Total_Spending'].values
    pca_df['Income'] = df_clean['Income'].values

    fig = px.scatter(
        pca_df, x="PC1", y="PC2", color="Cluster",
        color_discrete_sequence=CLUSTER_COLORS[:k],
        size="Spending", hover_data=["Income", "Spending"],
        template="plotly_white", opacity=0.75,
        title="PCA 2-D Cluster Visualisation",
    )
    fig.update_layout(margin=dict(t=45, b=20, l=10, r=10), height=380)
    show_plot(fig)

# Cluster means (used in Step 2 and Step 3)
prof = df_clean[NUMERIC_FEATURES].copy()
prof['Cluster'] = labels
cluster_means = prof.groupby('Cluster')[NUMERIC_FEATURES].mean()
overall = prof[NUMERIC_FEATURES].mean()


# ==================================================================
# STEP 2: PREDICT NEW CUSTOMER (USER INPUT)
# ==================================================================
section("🔮 Step 2: Enter Customer Details to Predict Segment")

with st.form("predict_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        education = st.selectbox("Education", ["Graduate", "Postgraduate", "Undergraduate"])
        living = st.selectbox("Living with", ["Partner", "Alone"])
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        income = st.number_input("Income ($)", min_value=0, value=50000, step=1000)
        children = st.number_input("Total children", min_value=0, max_value=10, value=0)

    with c2:
        recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=365, value=30)
        tenure = st.number_input("Customer tenure (days)", min_value=0, max_value=3000, value=300)
        total_spend = st.number_input("Total spending ($)", min_value=0, value=400, step=50)
        web_visits = st.number_input("Web visits / month", min_value=0, max_value=50, value=5)

    with c3:
        deals = st.number_input("Deal purchases", min_value=0, max_value=50, value=2)
        web_purch = st.number_input("Web purchases", min_value=0, max_value=50, value=3)
        catalog_purch = st.number_input("Catalog purchases", min_value=0, max_value=50, value=2)
        store_purch = st.number_input("Store purchases", min_value=0, max_value=50, value=4)
        complain = st.selectbox("Complained?", [0, 1])
        response = st.selectbox("Responded to campaign?", [0, 1])

    submitted = st.form_submit_button("🔮 Predict Segment & Load Playbooks")

if submitted:
    input_dict = {
        'Education': education,
        'Living_with': living,
        'Income': income,
        'Recency': recency,
        'NumDealsPurchases': deals,
        'NumWebPurchases': web_purch,
        'NumCatalogPurchases': catalog_purch,
        'NumStorePurchases': store_purch,
        'NumWebVisitsMonth': web_visits,
        'Complain': complain,
        'Response': response,
        'Age': age,
        'Customer_Tenure_days': tenure,
        'Total_Spending': total_spend,
        'Total_Children': children,
    }
    try:
        cluster_id = predict_cluster(input_dict, artifacts)
        st.session_state.predicted_cluster = cluster_id
        st.session_state.predicted_input = input_dict
        st.session_state.prediction_done = True
    except Exception as e:
        st.session_state.prediction_done = False
        st.error(f"Prediction failed: {e}")


# ==================================================================
# STEP 3: SEGMENTS & MARKETING PLAYBOOKS (LOADED AFTER PREDICTION)
# ==================================================================
section("👥 Step 3: Customer Segments & Tailored Marketing Playbooks")

if not st.session_state.prediction_done:
    st.markdown("""
    <div class="locked-box">
        <h3 style="margin:0 0 0.5rem 0; color:#3730a3;">🔒 Playbooks Locked</h3>
        <p style="margin:0;">Enter customer details in <b>Step 2</b> above and click <b>🔮 Predict Segment & Load Playbooks</b> to load the tailored marketing strategies.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    pred_cid = st.session_state.predicted_cluster
    pred_input = st.session_state.predicted_input

    # Predicted customer's segment & marketing plan
    stats = cluster_means.loc[pred_cid]
    plan = get_marketing_strategy(stats, overall)
    count = int((labels == pred_cid).sum())
    pct = count / len(labels) * 100

    st.markdown("#### ✅ Predicted Customer Segment & Recommended Marketing")
    render_segment_card(
        cluster_id=pred_cid,
        stats=stats,
        plan=plan,
        count=count,
        pct=pct,
        highlight_label="Predicted Match",
    )

    st.markdown("**📊 Compare Predicted Customer vs Segment Average**")
    compare = pd.DataFrame({
        "Your customer": pd.Series(pred_input)[NUMERIC_FEATURES].values,
        "Segment avg": stats.values,
    }, index=NUMERIC_FEATURES)
    st.dataframe(compare.round(1), use_container_width=True)

    st.markdown("---")
    st.markdown("#### 🗂️ All Customer Segments & Marketing Playbooks")

    for cluster_id in sorted(cluster_means.index):
        c_stats = cluster_means.loc[cluster_id]
        c_plan = get_marketing_strategy(c_stats, overall)
        c_count = int((labels == cluster_id).sum())
        c_pct = c_count / len(labels) * 100
        render_segment_card(
            cluster_id=cluster_id,
            stats=c_stats,
            plan=c_plan,
            count=c_count,
            pct=c_pct,
            highlight_label="Your Predicted Segment" if cluster_id == pred_cid else None,
        )

    # Radar + Summary Table
    col_radar, col_table = st.columns([1, 1])

    with col_radar:
        radar_features = [
            'Income', 'Total_Spending', 'Age', 'Total_Children',
            'Customer_Tenure_days', 'NumWebPurchases', 'NumStorePurchases', 'Recency',
        ]
        cm = cluster_means[radar_features]
        cm_norm = (cm - cm.min()) / (cm.max() - cm.min() + 1e-9)

        fig = go.Figure()
        for cid in cm_norm.index:
            vals = cm_norm.loc[cid].tolist()
            vals.append(vals[0])
            fig.add_trace(go.Scatterpolar(
                r=vals,
                theta=radar_features + [radar_features[0]],
                fill='toself',
                name=f"Cluster {cid}",
                line=dict(color=CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]),
                opacity=0.65,
            ))
        fig.update_layout(
            title="Segment Radar Comparison",
            template="plotly_white",
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            margin=dict(t=45, b=20, l=20, r=20),
            height=420,
        )
        show_plot(fig)

    with col_table:
        st.markdown("**📋 Segment Summary Table**")
        table = cluster_means.round(1).copy()
        table.insert(0, "Segment", [name_cluster(cluster_means.loc[c], overall) for c in cluster_means.index])
        table.insert(1, "Size", [int((labels == c).sum()) for c in cluster_means.index])
        st.dataframe(table, use_container_width=True, height=375)

    out = df_clean.copy()
    out['Cluster'] = labels
    out['Cluster_Name'] = [name_cluster(cluster_means.loc[c], overall) for c in labels]
    st.download_button(
        "⬇️ Download Clustered Customers CSV",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name="smartcart_clustered.csv",
        mime="text/csv",
    )


# ==================================================================
# STEP 4: DATA PIPELINE & FEATURE ENGINEERING SUMMARY
# ==================================================================
section("⚙️ Step 4: Data Preprocessing & Feature Engineering Summary")

with st.expander("🔍 View Raw Data, Preprocessing & Engineered Features Details", expanded=False):
    tab1, tab2, tab3 = st.tabs(["Raw Data Preview", "Preprocessing", "Feature Engineering"])

    with tab1:
        st.dataframe(df_raw.head(50), use_container_width=True, height=300)
        st.caption(f"Dataset shape: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Missing Values (Raw)**")
            mb = df_raw.isnull().sum()
            mb = mb[mb > 0]
            if mb.empty:
                st.success("No missing values.")
            else:
                st.dataframe(mb.rename("Missing").to_frame(), use_container_width=True)
        with c2:
            st.markdown("**Missing Values (After Median Imputation)**")
            ma = preprocess(df_raw).isnull().sum()
            ma = ma[ma > 0]
            if ma.empty:
                st.success("✅ All missing values handled (Income → median).")
            else:
                st.dataframe(ma.rename("Missing").to_frame(), use_container_width=True)

        st.markdown("**Education & Living Status Compression**")
        c3, c4 = st.columns(2)
        with c3:
            ed = df_feat['Education'].value_counts().reset_index()
            ed.columns = ["Education", "Count"]
            fig = px.bar(ed, x="Education", y="Count", text="Count",
                         color_discrete_sequence=["#667eea"], template="plotly_white")
            fig.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=260)
            show_plot(fig)
        with c4:
            lw = df_feat['Living_with'].value_counts().reset_index()
            lw.columns = ["Living_with", "Count"]
            fig = px.bar(lw, x="Living_with", y="Count", text="Count",
                         color_discrete_sequence=["#764ba2"], template="plotly_white")
            fig.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=260)
            show_plot(fig)

    with tab3:
        st.markdown(
            "**Engineered Features:** `Age` (from Year_Birth), `Customer_Tenure_days` (from Dt_Customer), "
            "`Total_Spending` (Fruits + Fish + Gold + Meat + Sweet), `Total_Children` (Kidhome + Teenhome), "
            "`Education` (compressed to 3 groups), and `Living_with` (Partner vs Alone)."
        )
        c5, c6 = st.columns(2)
        with c5:
            fig = px.histogram(df_clean, x="Total_Spending", nbins=35,
                               color_discrete_sequence=["#43e97b"], template="plotly_white")
            fig.update_layout(title="Total Spending Distribution", margin=dict(t=40, b=20, l=10, r=10), height=280)
            show_plot(fig)
        with c6:
            fig = px.histogram(df_clean, x="Customer_Tenure_days", nbins=35,
                               color_discrete_sequence=["#f5576c"], template="plotly_white")
            fig.update_layout(title="Customer Tenure Distribution", margin=dict(t=40, b=20, l=10, r=10), height=280)
            show_plot(fig)

        corr = df_clean[NUMERIC_FEATURES].corr()
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            template="plotly_white",
        )
        fig.update_layout(title="Feature Correlation Heatmap", margin=dict(t=45, b=20, l=10, r=10), height=450)
        show_plot(fig)


# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("""
<div class="footer">
    SmartCart Customer Segmentation & Marketing Strategy Dashboard · Streamlit + scikit-learn
</div>
""", unsafe_allow_html=True)