"""
SmartCart Customer Segmentation — Backend Logic + Marketing Recommendation Engine
Matches project.ipynb preprocessing & feature engineering
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

EDUCATION_MAP = {
    'Basic': 'Undergraduate',
    '2n Cycle': 'Undergraduate',
    'Graduation': 'Graduate',
    'Master': 'Postgraduate',
    'PhD': 'Postgraduate',
}

LIVING_MAP = {
    'Married': 'Partner',
    'Together': 'Partner',
    'Single': 'Alone',
    'Divorced': 'Alone',
    'Widow': 'Alone',
    'Absurd': 'Alone',
    'YOLO': 'Alone',
}

DROP_COLS = [
    'ID', 'Year_Birth', 'Marital_Status', 'Kidhome', 'Teenhome',
    'Dt_Customer', 'MntWines', 'MntFruits', 'MntMeatProducts',
    'MntFishProducts', 'MntSweetProducts', 'MntGoldProds',
]

NUMERIC_FEATURES = [
    'Income', 'Recency', 'NumDealsPurchases', 'NumWebPurchases',
    'NumCatalogPurchases', 'NumStorePurchases', 'NumWebVisitsMonth',
    'Complain', 'Response', 'Age', 'Customer_Tenure_days',
    'Total_Spending', 'Total_Children',
]

CATEGORICAL_FEATURES = ['Education', 'Living_with']

CLUSTER_COLORS = [
    '#667eea', '#f5576c', '#43e97b', '#fa709a',
    '#4facfe', '#fee140', '#764ba2', '#00f2fe',
    '#f093fb', '#30cfd0',
]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'Income' in df.columns:
        df['Income'] = df['Income'].fillna(df['Income'].median())
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['Age'] = 2026 - df['Year_Birth']

    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], dayfirst=True)
    reference_date = df['Dt_Customer'].max()
    df['Customer_Tenure_days'] = (reference_date - df['Dt_Customer']).dt.days

    # Total spending (matching notebook logic)
    df['Total_Spending'] = (
        df['MntFruits'] + df['MntFishProducts'] + df['MntGoldProds']
        + df['MntMeatProducts'] + df['MntSweetProducts']
    )

    df['Total_Children'] = df['Kidhome'] + df['Teenhome']

    df['Education'] = df['Education'].replace(EDUCATION_MAP)
    df['Living_with'] = df['Marital_Status'].replace(LIVING_MAP)

    return df


def get_clean_features(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in DROP_COLS if c in df.columns]
    return df.drop(columns=cols)


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col)
            X = pd.concat([X, dummies], axis=1)
    return X


def fit_clusters(df: pd.DataFrame, k: int = 4, random_state: int = 42) -> dict:
    X = encode_features(df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    return {
        'kmeans': kmeans,
        'scaler': scaler,
        'X': X,
        'X_scaled': X_scaled,
        'labels': labels,
        'pca': pca,
        'X_pca': X_pca,
        'feature_columns': X.columns.tolist(),
        'k': k,
    }


def evaluate_k(df: pd.DataFrame, k_range=range(2, 11)):
    X = encode_features(df)
    X_scaled = StandardScaler().fit_transform(X)
    inertias, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X_scaled, labels))
    return list(k_range), inertias, sils


def predict_cluster(input_dict: dict, artifacts: dict) -> int:
    X = encode_features(pd.DataFrame([input_dict]))
    X = X.reindex(columns=artifacts['feature_columns'], fill_value=0)
    X_scaled = artifacts['scaler'].transform(X)
    return int(artifacts['kmeans'].predict(X_scaled)[0])


def name_cluster(stats: pd.Series, overall: pd.Series) -> str:
    spend_ratio = stats['Total_Spending'] / max(overall['Total_Spending'], 1e-9)
    income_ratio = stats['Income'] / max(overall['Income'], 1e-9)
    age = stats['Age']
    children = stats['Total_Children']

    if spend_ratio > 1.3 and income_ratio > 1.15:
        return "👑 High-Value Champions"
    if spend_ratio > 1.1:
        return "💎 Loyal Spenders"
    if age < 42 and children == 0:
        return "🚀 Young Professionals"
    if children >= 1 and spend_ratio < 0.8:
        return "👨‍👩‍👧 Family Budgeters"
    if income_ratio < 0.8:
        return "💰 Budget Conscious"
    if spend_ratio < 0.6:
        return "🛒 Occasional Shoppers"
    return "📊 Regular Customers"


def get_marketing_strategy(stats: pd.Series, overall: pd.Series) -> dict:
    """
    Generates tailored marketing recommendations based on cluster profile.
    """
    segment = name_cluster(stats, overall)

    playbooks = {
        "👑 High-Value Champions": {
            "objective": "Retain VIP loyalty, maximize lifetime value, and drive brand advocacy.",
            "campaigns": [
                "Exclusive VIP membership with early access to new launches.",
                "Personalized concierge / dedicated account manager for premium buyers.",
                "High-ticket cross-sell bundles (e.g., gourmet + premium wine collections).",
                "Referral rewards program with luxury incentives."
            ],
            "channels": "Catalog + Email + Personal Outreach + Mobile App",
            "offer": "Tiered VIP rewards, complimentary shipping, invite-only previews",
            "kpi": "CLV, Retention Rate, AOV (Average Order Value)"
        },
        "💎 Loyal Spenders": {
            "objective": "Increase purchase frequency and convert loyal buyers into brand champions.",
            "campaigns": [
                "Tiered loyalty points with bonus multipliers on repeat purchases.",
                "Subscription / auto-replenish options for frequently bought items.",
                "Early-bird seasonal bundles and catalog-exclusive drops.",
                "Post-purchase upsell flows via personalized email sequences."
            ],
            "channels": "Email + Catalog + Web Retargeting",
            "offer": "Buy-more-save-more bundles, double loyalty points weekends",
            "kpi": "Purchase Frequency, Repeat Rate, Cross-sell Revenue"
        },
        "🚀 Young Professionals": {
            "objective": "Capture fast-growing, digitally native buyers with trendy, convenient offers.",
            "campaigns": [
                "Social media & influencer campaigns (Instagram/TikTok promo codes).",
                "Mobile-first flash sales and limited-time web deals.",
                "Trendy curated starter bundles and sustainable/eco product lines.",
                "Gamified loyalty & referral rewards shared via social channels."
            ],
            "channels": "Social Media + Web + Mobile Push Notifications",
            "offer": "Flash discounts, first-order coupons, student/young-pro bundles",
            "kpi": "Conversion Rate, Engagement Rate, New-to-Repeat Rate"
        },
        "👨‍👩‍👧 Family Budgeters": {
            "objective": "Drive volume with family-sized value packs while keeping spend efficient.",
            "campaigns": [
                "Family/bulk value packs and multi-buy discounts.",
                "Seasonal & back-to-school / holiday bundle promotions.",
                "Loyalty points on everyday essentials & store pickup perks.",
                "Email newsletters with weekly meal/gift planning ideas."
            ],
            "channels": "Email + Store + Web + SMS Deals",
            "offer": "Volume discounts, bundle-and-save, coupon codes",
            "kpi": "Basket Size, Units per Order, Repeat Purchase Rate"
        },
        "💰 Budget Conscious": {
            "objective": "Convert price-sensitive shoppers into profitable repeat buyers.",
            "campaigns": [
                "Targeted deal alerts and limited-time discount coupons.",
                "Buy-One-Get-One (BOGO) or clearance bundle campaigns.",
                "Re-engagement emails highlighting lowest-price picks.",
                "Loyalty punch cards rewarding small frequent purchases."
            ],
            "channels": "Deals Page + Email + SMS + Web",
            "offer": "Coupons, price-match promos, clearance bundles",
            "kpi": "Deal Redemption Rate, Conversion Rate, Cost per Acquisition"
        },
        "🛒 Occasional Shoppers": {
            "objective": "Reactivate dormant/low-frequency buyers and build a purchase habit.",
            "campaigns": [
                "Win-back / 'We miss you' email campaigns with a time-limited voucher.",
                "Cart abandonment reminders and low-threshold free-shipping offers.",
                "Personalized 'Because you browsed...' trending product recommendations.",
                "Short post-purchase feedback surveys to improve engagement."
            ],
            "channels": "Email + Web Retargeting + Push Notifications",
            "offer": "Free shipping over low threshold, 10–15% win-back voucher",
            "kpi": "Reactivation Rate, Web Visits to Purchase, CTR"
        },
        "📊 Regular Customers": {
            "objective": "Nurture steady buyers toward higher spend tiers with relevant offers.",
            "campaigns": [
                "Personalized product recommendations based on past category spend.",
                "Tiered milestone rewards (e.g., spend $X get $Y off).",
                "Targeted web visit nudges & catalog drops matching their interests.",
                "Feedback & review programs to boost engagement and loyalty."
            ],
            "channels": "Email + Web + Catalog",
            "offer": "Milestone discounts, personalized bundles",
            "kpi": "AOV, Category Penetration, Engagement Score"
        }
    }

    plan = playbooks.get(segment, playbooks["📊 Regular Customers"]).copy()

    dynamic_tips = []
    if stats['Recency'] > overall['Recency'] * 1.15:
        dynamic_tips.append(
            f"⏰ High recency ({stats['Recency']:.0f} days avg): prioritize win-back email & retargeting ads."
        )
    if stats['NumDealsPurchases'] > overall['NumDealsPurchases'] * 1.2:
        dynamic_tips.append(
            "🏷️ Heavy deal usage: leverage time-limited coupons and flash sales rather than permanent markdowns."
        )
    if stats['NumWebVisitsMonth'] > overall['NumWebVisitsMonth'] * 1.15:
        dynamic_tips.append(
            "🌐 High web browsing: use on-site popups, cart-abandonment flows, and personalized banners."
        )
    if stats['NumStorePurchases'] > overall['NumStorePurchases'] * 1.15:
        dynamic_tips.append(
            "🏬 Strong in-store preference: run in-store loyalty events and printed catalog drops."
        )
    if stats['NumCatalogPurchases'] > overall['NumCatalogPurchases'] * 1.15:
        dynamic_tips.append(
            "📬 High catalog responsiveness: invest in seasonal print/digital catalogs with exclusive SKUs."
        )
    if stats['Total_Children'] >= 1.5:
        dynamic_tips.append(
            "👨‍👩‍👧 Parent household: bundle family-value packs and run holiday/school campaigns."
        )

    plan['dynamic_tips'] = dynamic_tips
    plan['segment'] = segment
    return plan