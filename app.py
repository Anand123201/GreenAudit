
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="GreenAudit | Sustainability Analytics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #F5F8F5;
    color: #183B2B;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #103D2A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px;
    border-radius: 9px;
}

/* Branding */

.brand-title {
    font-size: 29px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -1px;
}

.brand-subtitle {
    color: #C6E4D1;
    font-size: 12px;
    margin-top: -8px;
}

/* Page headings */

.main-heading {
    font-size: 34px;
    font-weight: 800;
    color: #17452F;
    letter-spacing: -1px;
    margin-bottom: 5px;
}

.page-description {
    color: #718477;
    font-size: 14px;
    margin-bottom: 25px;
}

/* KPI cards */

div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E4EDE6;
    padding: 21px 20px;
    border-radius: 15px;
    box-shadow: 0 3px 12px rgba(25, 70, 45, 0.04);
}

div[data-testid="stMetricLabel"] {
    color: #728477;
    font-size: 13px;
}

div[data-testid="stMetricValue"] {
    color: #17452F;
    font-size: 27px;
    font-weight: 750;
}

/* Section headings */

.section-heading {
    font-size: 19px;
    font-weight: 750;
    color: #17452F;
    margin-top: 12px;
    margin-bottom: 12px;
}

/* General panels */

.panel {
    background: #FFFFFF;
    border: 1px solid #E4EDE6;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 15px;
}

/* Result card */

.result-card {
    background: linear-gradient(135deg, #103D2A, #23764A);
    padding: 30px;
    border-radius: 18px;
    color: white;
    text-align: center;
    margin-top: 20px;
}

.result-label {
    font-size: 14px;
    color: #D5EBDD;
}

.result-value {
    font-size: 38px;
    font-weight: 800;
    margin: 8px 0;
}

.result-caption {
    font-size: 12px;
    color: #D5EBDD;
}

/* Buttons */

.stButton > button {
    background-color: #17643D;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 11px 22px;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background-color: #10472D;
    color: white;
    border: none;
}

/* Input fields */

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 9px;
    border-color: #DCE8DE;
}

label {
    color: #315B43 !important;
    font-weight: 600 !important;
}

/* Distinct Calculator layout */

.calculator-hero {
    background: linear-gradient(120deg, #E5F3E9, #F7FBF7);
    border: 1px solid #D8E9DC;
    padding: 25px;
    border-radius: 17px;
    margin-bottom: 22px;
}

.calculator-panel {
    background: #FFFFFF;
    border: 1px solid #E3ECE5;
    border-radius: 16px;
    padding: 22px;
}

.calculator-side {
    background: #103D2A;
    padding: 25px;
    border-radius: 16px;
    color: white;
}

.calculator-side h3,
.calculator-side p,
.calculator-side h4 {
    color: white;
}

/* Distinct ML layout */

.ml-hero {
    background: linear-gradient(120deg, #103D2A, #23764A);
    padding: 27px;
    border-radius: 17px;
    color: white;
    margin-bottom: 22px;
}

.ml-hero h2,
.ml-hero p {
    color: white;
}

.ml-section {
    background: white;
    border: 1px solid #E2EBE4;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 15px;
}

/* Footer */

.footer {
    text-align: center;
    color: #829187;
    font-size: 12px;
    padding: 25px 0 5px;
}

/* Responsive adjustments */

@media (max-width: 768px) {
    .main-heading {
        font-size: 27px;
    }

    .result-value {
        font-size: 29px;
    }

    .calculator-hero,
    .ml-hero {
        padding: 18px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD MODEL AND DATASET
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load("models/carbon_emissions_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("data/converted_file.csv")


try:
    model = load_model()
    df = load_data()

except Exception as error:
    st.error(f"Unable to load application files: {error}")
    st.stop()


TARGET = "Carbon_Emissions_kgCO2"


# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def create_input_data(
    clothing, food, housing, energy,
    water, transport, consumption, recycling
):
    return pd.DataFrame([{
        "Clothing_Spend_per_Month": clothing,
        "Food_Type": food,
        "Housing_Type": housing,
        "Energy_Usage_kWh_per_Month": energy,
        "Water_Usage_Liters_per_Day": water,
        "Transportation_Mode": transport,
        "Consumption_Spend_per_Month": consumption,
        "Recycling_Habits": recycling
    }])


def display_result(prediction, heading):

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">{heading}</div>
            <div class="result-value">
                {prediction:,.2f} kg CO₂
            </div>
            <div class="result-caption">
                Estimated using the trained regression pipeline
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def calculate_feature_contributions(features):
    """
    Explain the prediction using the deterministic target formula
    verified in the supplied dataset. Contributions sum to prediction.
    """
    baseline = 82.5

    contributions = {
        "Clothing spend": 0.01 * features["Clothing_Spend_per_Month"],
        "Energy usage": 0.50 * features["Energy_Usage_kWh_per_Month"],
        "Water usage": 0.05 * features["Water_Usage_Liters_per_Day"],
        "Consumption spend": 0.005 * features["Consumption_Spend_per_Month"],
        "Food type": {
            "Non-Vegetarian": 0,
            "Mixed": -10,
            "Vegan": -25,
            "Vegetarian": -20,
        }[features["Food_Type"]],
        "Housing type": {
            "Apartment": 0,
            "Dormitory": -15,
            "Own_House": 15,
            "Shared_House": -7.5,
        }[features["Housing_Type"]],
        "Transportation": {
            "Public_Transport": 0,
            "Bicycle": -20,
            "Car": 80,
            "Walking": -20,
        }[features["Transportation_Mode"]],
        "Recycling habits": {
            "Always": 0,
            "Sometimes": 5,
            "Never": 12.5,
        }[features["Recycling_Habits"]],
    }

    return baseline, contributions


# ==================================================
# 5. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 5px 25px;">
            <div class="brand-title">🌿 GreenAudit</div>
            <div class="brand-subtitle">
                SMART SUSTAINABILITY ANALYTICS
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("##### WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Carbon Calculator",
            "ML Prediction"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("##### ABOUT GREENAUDIT")

    st.caption(
        "An interactive sustainability analytics platform "
        "exploring lifestyle patterns and estimated carbon emissions."
    )

    st.markdown("---")

    st.caption("PROJECT STATUS")
    st.markdown("🟢 Application ready")

    st.markdown(
        """
        <div style="
            position: relative;
            padding-top: 35px;
            font-size: 11px;
            color: #C6E4D1;
        ">
            GreenAudit v1.0<br>
            Built with Python & Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 6. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-heading">Sustainability Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-description">'
        'Monitor emissions patterns and explore lifestyle '
        'factors across the available dataset.'
        '</div>',
        unsafe_allow_html=True
    )

    # KPI calculations

    total_records = len(df)
    average = df[TARGET].mean()
    highest = df[TARGET].max()
    lowest = df[TARGET].min()

    # KPI cards

    c1, c2, c3, c4 = st.columns(4, gap="medium")

    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("Average Emissions", f"{average:.2f} kg")
    c3.metric("Highest Emissions", f"{highest:.2f} kg")
    c4.metric("Lowest Emissions", f"{lowest:.2f} kg")

    st.markdown("<br>", unsafe_allow_html=True)

    # Carbon emissions distribution

    st.markdown(
        '<div class="section-heading">'
        'Carbon Emissions Distribution'
        '</div>',
        unsafe_allow_html=True
    )

    fig, ax = plt.subplots(figsize=(11, 3.5), dpi=110)

    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.hist(
        df[TARGET],
        bins=18,
        color="#278653",
        edgecolor="white",
        linewidth=1.2,
        alpha=0.9
    )

    ax.axvline(
        average,
        color="#D97706",
        linestyle="--",
        linewidth=2,
        label=f"Average: {average:.1f} kg"
    )

    ax.set_xlabel("Carbon Emissions (kg CO₂)", color="#53685A")
    ax.set_ylabel("Number of Records", color="#53685A")

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#E4EDE6")

    ax.tick_params(colors="#728477")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False)

    plt.tight_layout()

    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # Category analysis

    st.markdown("<br>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2, gap="large")

    # Transportation insights

    with chart_col1:

        st.markdown(
            '<div class="section-heading">'
            'Transportation Insights'
            '</div>',
            unsafe_allow_html=True
        )

        transport_data = (
            df.groupby("Transportation_Mode")[TARGET]
            .mean()
            .sort_values(ascending=True)
        )

        fig, ax = plt.subplots(figsize=(5, 3.2), dpi=110)

        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        bars = ax.barh(
            transport_data.index,
            transport_data.values,
            color=[
                "#B7D9C3",
                "#80BC95",
                "#449D6B",
                "#17643D"
            ][:len(transport_data)],
            height=0.55
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=4,
            fontsize=9,
            color="#315B43"
        )

        ax.set_xlabel("Average Emissions (kg)", color="#53685A")

        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#E4EDE6")

        ax.tick_params(colors="#728477")
        ax.grid(axis="x", alpha=0.18)

        plt.tight_layout()

        st.pyplot(fig, width="stretch")
        plt.close(fig)

    # Food preference insights

    with chart_col2:

        st.markdown(
            '<div class="section-heading">'
            'Food Preference Insights'
            '</div>',
            unsafe_allow_html=True
        )

        food_data = (
            df.groupby("Food_Type")[TARGET]
            .mean()
            .sort_values(ascending=True)
        )

        fig, ax = plt.subplots(figsize=(5, 3.2), dpi=110)

        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        bars = ax.barh(
            food_data.index,
            food_data.values,
            color=[
                "#B7D9C3",
                "#80BC95",
                "#449D6B",
                "#17643D"
            ][:len(food_data)],
            height=0.55
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=4,
            fontsize=9,
            color="#315B43"
        )

        ax.set_xlabel("Average Emissions (kg)", color="#53685A")

        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#E4EDE6")

        ax.tick_params(colors="#728477")
        ax.grid(axis="x", alpha=0.18)

        plt.tight_layout()

        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.info(
        "Dataset note: The target variable in this dataset "
        "was found to follow an exactly reconstructible "
        "linear formula. These charts describe this dataset "
        "and should not be interpreted as independently "
        "validated real-world emission measurements."
    )


# ==================================================
# 7. CARBON CALCULATOR
# ==================================================

elif page == "Carbon Calculator":

    st.markdown(
        '<div class="main-heading">Carbon Footprint Calculator</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-description">'
        'Understand how your everyday lifestyle choices relate to carbon emissions.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="calculator-hero">
            <h3 style="color:#17452F;margin-top:0;">
                🌱 Calculate your environmental impact
            </h3>
            <p style="color:#587463;margin-bottom:0;">
                Enter your resource consumption and lifestyle details
                to generate an estimated carbon footprint.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    left, right = st.columns([1.65, 1], gap="large")

    with left:

        st.markdown("### Your Lifestyle Details")

        with st.container(border=True):

            st.markdown("#### Resource Consumption")

            clothing = st.number_input(
                "Monthly clothing expenditure",
                min_value=0,
                value=1000,
                step=100,
                key="calc_clothing"
            )

            energy = st.number_input(
                "Monthly electricity usage (kWh)",
                min_value=0,
                value=200,
                step=10,
                key="calc_energy"
            )

            water = st.number_input(
                "Daily water usage (litres)",
                min_value=0,
                value=100,
                step=10,
                key="calc_water"
            )

            consumption = st.number_input(
                "Monthly consumption expenditure",
                min_value=0,
                value=3000,
                step=100,
                key="calc_consumption"
            )

        with st.container(border=True):

            st.markdown("#### Lifestyle Preferences")

            food = st.selectbox(
                "Food preference",
                ["Vegetarian", "Non-Vegetarian", "Vegan", "Mixed"],
                key="calc_food"
            )

            housing = st.selectbox(
                "Housing type",
                ["Apartment", "Own_House", "Dormitory", "Shared_House"],
                key="calc_housing"
            )

            transport = st.selectbox(
                "Transportation",
                ["Public_Transport", "Bicycle", "Car", "Walking"],
                key="calc_transport"
            )

            recycling = st.selectbox(
                "Recycling habits",
                ["Always", "Sometimes", "Never"],
                key="calc_recycling"
            )

        calculate = st.button(
            "Calculate My Carbon Footprint →",
            use_container_width=True,
            key="calc_submit"
        )

    with right:

        st.markdown(
            """
            <div class="calculator-side">
                <h3>🌍 Your Impact</h3>
                <p style="font-size:13px;">
                    Complete the form to estimate emissions
                    associated with your selected lifestyle.
                </p>
                <hr style="border-color:#65977A;">
                <h4>What is considered?</h4>
                <p style="font-size:13px;">⚡ Electricity consumption</p>
                <p style="font-size:13px;">👕 Clothing expenditure</p>
                <p style="font-size:13px;">🥗 Food preferences</p>
                <p style="font-size:13px;">🚗 Transportation</p>
                <p style="font-size:13px;">♻️ Recycling habits</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### About this estimate")

        st.caption(
            "The estimate uses the trained regression pipeline "
            "and the relationships present in the supplied dataset."
        )

        st.caption(
            "It is not a verified real-world personal carbon footprint."
        )

    if calculate:

        input_data = create_input_data(
            clothing, food, housing, energy,
            water, transport, consumption, recycling
        )

        prediction = model.predict(input_data)[0]

        st.session_state["calculator_result"] = prediction

    if "calculator_result" in st.session_state:

        st.markdown("<br>", unsafe_allow_html=True)

        display_result(
            st.session_state["calculator_result"],
            "YOUR ESTIMATED CARBON FOOTPRINT"
        )


# ==================================================
# 8. ML PREDICTION
# ==================================================

elif page == "ML Prediction":

    st.markdown(
        '<div class="main-heading">ML Prediction Studio</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-description">'
        'Explore the trained regression pipeline and generate '
        'carbon-emissions estimates.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="ml-hero">
            <h2>🧠 Machine Learning Workspace</h2>
            <p>
                Configure eight input features and generate
                an estimate using your trained Linear Regression pipeline.
            </p>
            <p style="font-size:12px;">
                MODEL: LINEAR REGRESSION &nbsp; | &nbsp;
                FEATURES: 8 &nbsp; | &nbsp;
                OUTPUT: KG CO₂
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Configure Prediction Features")

    left, right = st.columns(2, gap="large")

    with left:

        with st.container(border=True):

            st.markdown("#### 📊 Numerical Features")

            clothing = st.number_input(
                "Clothing spend per month",
                min_value=0,
                value=1000,
                step=100,
                key="ml_clothing"
            )

            energy = st.number_input(
                "Energy usage (kWh/month)",
                min_value=0,
                value=200,
                step=10,
                key="ml_energy"
            )

            water = st.number_input(
                "Water usage (litres/day)",
                min_value=0,
                value=100,
                step=10,
                key="ml_water"
            )

            consumption = st.number_input(
                "Consumption spend per month",
                min_value=0,
                value=3000,
                step=100,
                key="ml_consumption"
            )

    with right:

        with st.container(border=True):

            st.markdown("#### 🌿 Categorical Features")

            food = st.selectbox(
                "Food type",
                ["Vegetarian", "Non-Vegetarian", "Vegan", "Mixed"],
                key="ml_food"
            )

            housing = st.selectbox(
                "Housing type",
                ["Apartment", "Own_House", "Dormitory", "Shared_House"],
                key="ml_housing"
            )

            transport = st.selectbox(
                "Transportation mode",
                ["Public_Transport", "Bicycle", "Car", "Walking"],
                key="ml_transport"
            )

            recycling = st.selectbox(
                "Recycling habits",
                ["Always", "Sometimes", "Never"],
                key="ml_recycling"
            )

    st.markdown("<br>", unsafe_allow_html=True)

    predict = st.button(
        "Run Machine Learning Prediction →",
        use_container_width=True,
        key="ml_submit"
    )

    if predict:

        input_data = create_input_data(
            clothing, food, housing, energy,
            water, transport, consumption, recycling
        )

        prediction = model.predict(input_data)[0]

        st.session_state["ml_result"] = prediction
        st.session_state["ml_features"] = {
            "Clothing_Spend_per_Month": clothing,
            "Food_Type": food,
            "Housing_Type": housing,
            "Energy_Usage_kWh_per_Month": energy,
            "Water_Usage_Liters_per_Day": water,
            "Transportation_Mode": transport,
            "Consumption_Spend_per_Month": consumption,
            "Recycling_Habits": recycling,
        }

    if "ml_result" in st.session_state:

        st.markdown("<br>", unsafe_allow_html=True)

        display_result(
            st.session_state["ml_result"],
            "MACHINE LEARNING PREDICTION RESULT"
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Explainable Prediction")
        st.caption(
            "See how each input contributes to the estimated emissions. "
            "Positive values increase the estimate; negative values reduce it."
        )

        baseline, contributions = calculate_feature_contributions(
            st.session_state["ml_features"]
        )
        contribution_total = baseline + sum(contributions.values())
        model_prediction = st.session_state["ml_result"]

        baseline_col, contribution_col, check_col = st.columns(3)
        baseline_col.metric("Formula baseline", f"{baseline:.2f} kg CO₂")
        contribution_col.metric(
            "Net feature contribution",
            f"{sum(contributions.values()):+.2f} kg CO₂"
        )
        check_col.metric(
            "Explained total",
            f"{contribution_total:.2f} kg CO₂"
        )

        # Display contributions in a horizontal chart.
        chart_labels = list(contributions.keys())
        chart_values = list(contributions.values())
        chart_colors = [
            "#278653" if value >= 0 else "#D97706"
            for value in chart_values
        ]

        fig, ax = plt.subplots(figsize=(10, 4.5), dpi=110)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        bars = ax.barh(
            chart_labels,
            chart_values,
            color=chart_colors,
            height=0.62
        )
        ax.axvline(0, color="#53685A", linewidth=0.9)
        ax.set_xlabel("Contribution to predicted emissions (kg CO₂)")
        ax.set_title("Feature-level contribution breakdown")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#E4EDE6")
        ax.tick_params(colors="#53685A")
        ax.grid(axis="x", alpha=0.18)
        ax.bar_label(
            bars,
            labels=[f"{value:+.2f}" for value in chart_values],
            padding=4,
            fontsize=8
        )
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        with st.expander("View contribution details"):
            contribution_rows = [
                {"Feature": name, "Contribution (kg CO₂)": round(value, 2)}
                for name, value in contributions.items()
            ]
            st.dataframe(
                pd.DataFrame(contribution_rows),
                hide_index=True,
                use_container_width=True
            )
            st.caption(
                "Positive contributions increase the estimate; negative "
                "contributions decrease it. The baseline plus all feature "
                "contributions reconstructs the dataset's verified target formula."
            )

        if abs(contribution_total - model_prediction) < 0.01:
            st.success(
                "Explanation check passed: baseline + feature contributions "
                "matches the model prediction."
            )
        else:
            st.warning(
                "The formula-based explanation does not match the saved model "
                "prediction for these inputs. Review the model pipeline and "
                "formula before interpreting the chart."
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Model Details")

        a, b, c = st.columns(3)

        a.metric("Algorithm", "Linear Regression")
        b.metric("Input Features", "8")
        c.metric("Prediction Unit", "kg CO₂")

        st.info(
            "The current dataset has a deterministic target formula. "
            "This model reconstructs that relationship; its results "
            "do not establish real-world predictive accuracy."
        )


# ==================================================
# 9. PROJECT FOOTER
# ==================================================

st.markdown("---")

footer_col1, footer_col2, footer_col3 = st.columns(3)

with footer_col1:

    st.markdown("**🌿 GreenAudit**")
    st.caption("Smart Sustainability Analytics")

with footer_col2:

    st.markdown("**Built With**")
    st.caption("Python · Streamlit · Scikit-learn")

with footer_col3:

    st.markdown("**Project Information**")
    st.caption("Machine Learning & Data Analytics")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#829187;
        font-size:11px;
        padding:15px 0 5px;
    ">
        © 2026 GreenAudit | Developed as an academic project
        <br>
        Dataset: Campus Sustainability and Carbon Emissions Data (Kaggle)
    </div>
    """,
    unsafe_allow_html=True
)
