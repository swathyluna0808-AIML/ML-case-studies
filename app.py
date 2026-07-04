import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="ML Case Studies - Swathy K", layout="wide")

st.title("Machine Learning Case Studies")
st.caption("By Swathy K | IBM SkillsBuild Project Deployment")

tab1, tab2, tab3 = st.tabs(
    ["Dynamic Pricing Engine", "Recommendation Engine", "Market Intelligence System"]
)

# ---------------------------------------------------------------
# CASE STUDY 1: DYNAMIC PRICING ENGINE
# ---------------------------------------------------------------
with tab1:
    st.header("Dynamic Pricing Engine (Ride-Hailing)")
    st.write(
        "Predicts ride demand from price & competitor price, "
        "then finds the price point that maximises revenue."
    )

    np.random.seed(42)
    n = 500
    price = np.random.uniform(100, 1000, n)
    demand = 130 - 0.09 * price + np.random.normal(0, 4, n)
    demand = np.clip(demand, 5, None)
    competitor_price = price * 1.05
    df1 = pd.DataFrame({"price": price, "competitor_price": competitor_price, "demand": demand})

    X = df1[["price", "competitor_price"]]
    y = df1["demand"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model1 = LinearRegression()
    model1.fit(X_train, y_train)
    y_pred = model1.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5

    price_range = np.linspace(100, 990, 200)
    comp_range = price_range * 1.05
    pred_demand = model1.predict(np.column_stack([price_range, comp_range]))
    revenue = price_range * np.clip(pred_demand, 0, None)
    best_idx = np.argmax(revenue)
    best_price = price_range[best_idx]
    max_revenue = revenue[best_idx]

    col1, col2 = st.columns(2)
    with col1:
        st.metric("MAE", f"{mae:.2f}")
        st.metric("RMSE", f"{rmse:.2f}")
    with col2:
        st.metric("Best Price", f"₹{best_price:.0f}")
        st.metric("Max Revenue", f"₹{max_revenue:,.0f}")

    fig1, ax1 = plt.subplots(1, 2, figsize=(11, 4))
    ax1[0].scatter(df1["price"], df1["demand"], c=df1["demand"], cmap="viridis", s=15)
    ax1[0].set_title("Demand vs Price")
    ax1[0].set_xlabel("Price (₹)")
    ax1[0].set_ylabel("Demand (Riders)")

    ax1[1].plot(price_range, revenue, color="crimson", label="Revenue")
    ax1[1].axvline(best_price, linestyle="--", color="gray", label=f"Best Price ₹{best_price:.0f}")
    ax1[1].set_title("Price vs Revenue (Optimisation)")
    ax1[1].set_xlabel("Price (₹)")
    ax1[1].set_ylabel("Revenue (₹)")
    ax1[1].legend()
    st.pyplot(fig1)

    st.subheader("Try it yourself")
    user_price = st.slider("Choose a ride price (₹)", 100, 990, int(best_price))
    user_comp = user_price * 1.05
    pred = model1.predict([[user_price, user_comp]])[0]
    st.info(f"Predicted demand at ₹{user_price}: **{pred:.1f} riders** → Estimated revenue: **₹{user_price*max(pred,0):,.0f}**")

# ---------------------------------------------------------------
# CASE STUDY 2: RECOMMENDATION ENGINE
# ---------------------------------------------------------------
with tab2:
    st.header("End-to-End Movie Recommendation Engine")
    st.write("Collaborative filtering using cosine similarity on a user-item rating matrix.")

    np.random.seed(7)
    movies_list = [
        "Inception", "The Dark Knight", "Interstellar", "Avengers: Endgame",
        "The Matrix", "Parasite", "Forrest Gump", "Shutter Island",
        "The Godfather", "Good Will Hunting", "The Prestige", "Whiplash"
    ]
    n_users = 40
    ratings_data = []
    for uid in range(1, n_users + 1):
        rated_movies = np.random.choice(movies_list, size=np.random.randint(4, 9), replace=False)
        for m in rated_movies:
            ratings_data.append([uid, m, np.random.randint(1, 6)])
    df2 = pd.DataFrame(ratings_data, columns=["userId", "title", "rating"])

    user_item_matrix = df2.pivot_table(index="userId", columns="title", values="rating").fillna(0)
    similarity = cosine_similarity(user_item_matrix)
    similarity_df = pd.DataFrame(similarity, index=user_item_matrix.index, columns=user_item_matrix.index)

    def recommend_movies(user_id, top_n=5):
        similar_users = similarity_df[user_id].sort_values(ascending=False)[1:6].index
        watched = user_item_matrix.loc[user_id]
        watched = watched[watched > 0].index.tolist()
        recommendations = []
        for u in similar_users:
            m_list = user_item_matrix.loc[u]
            m_list = m_list[m_list > 0].index.tolist()
            for m in m_list:
                if m not in watched:
                    recommendations.append(m)
        return list(dict.fromkeys(recommendations))[:top_n]

    top_movies = df2["title"].value_counts().head(10)
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    top_movies.sort_values().plot(kind="barh", ax=ax2, color="teal")
    ax2.set_title("Top Rated Movies")
    ax2.set_xlabel("Number of Ratings")
    st.pyplot(fig2)

    st.subheader("Try it yourself")
    chosen_user = st.selectbox("Pick a user ID", user_item_matrix.index.tolist())
    recs = recommend_movies(chosen_user)
    st.success("Recommended movies: " + (", ".join(recs) if recs else "No new recommendations found"))

# ---------------------------------------------------------------
# CASE STUDY 3: MARKET INTELLIGENCE SYSTEM
# ---------------------------------------------------------------
with tab3:
    st.header("Market Intelligence System (BUY/SELL Signal)")
    st.write("Gradient Boosting Classifier generates trading signals from technical indicators.")

    np.random.seed(1)
    n_days = 500
    labels = np.random.randint(0, 2, n_days)
    close = [100.0]
    for lbl in labels[1:]:
        change = np.random.uniform(0.001, 0.01)
        close.append(close[-1] * (1 + change if lbl == 1 else 1 - change))
    data = pd.DataFrame({"Close": close})
    data["SMA_10"] = data["Close"].rolling(window=10).mean()
    data["Return"] = data["Close"].pct_change()
    data["Volatility"] = data["Return"].rolling(window=10).std()
    data = data.dropna().reset_index(drop=True)
    data["Target"] = (data["Close"].shift(-1) > data["Close"]).astype(int)
    data = data.dropna().reset_index(drop=True)

    X3 = data[["SMA_10", "Volatility"]]
    y3 = data["Target"]
    X_train3, X_test3, y_train3, y_test3 = train_test_split(X3, y3, test_size=0.2, random_state=42)
    model3 = GradientBoostingClassifier(random_state=42)
    model3.fit(X_train3, y_train3)
    y_pred3 = model3.predict(X_test3)
    acc = accuracy_score(y_test3, y_pred3)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Model Accuracy", f"{acc*100:.1f}%")
    with col2:
        latest_sma = data["SMA_10"].iloc[-1]
        latest_vol = data["Volatility"].iloc[-1]
        latest_pred = model3.predict([[latest_sma, latest_vol]])[0]
        signal = "BUY" if latest_pred == 1 else "SELL"
        st.metric("Latest Signal", signal)

    fig3, ax3 = plt.subplots(figsize=(9, 4))
    ax3.plot(data["Close"], label="Close Price")
    ax3.plot(data["SMA_10"], label="SMA-10", linestyle="--")
    ax3.set_title("Synthetic Stock Price Trend")
    ax3.set_xlabel("Trading Days")
    ax3.set_ylabel("Price (₹)")
    ax3.legend()
    st.pyplot(fig3)

    st.subheader("Try it yourself")
    sma_input = st.number_input("SMA-10 value", value=float(latest_sma))
    vol_input = st.number_input("Volatility value", value=float(latest_vol))
    pred_signal = model3.predict([[sma_input, vol_input]])[0]
    st.info(f"Predicted trading signal: **{'BUY' if pred_signal==1 else 'SELL'}**")

st.markdown("---")
st.caption("Deployed as part of IBM SkillsBuild Machine Learning Project Case Studies — Swathy K")
