import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Real Estate Analyzer",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Real Estate Price Analyzer")
st.markdown("Analyze property prices across Indian "
            "cities and predict property values "
            "using ML.")
st.markdown("---")

# Generate realistic Indian real estate dataset
@st.cache_data
def generate_data():
    np.random.seed(42)

    cities = {
        'Mumbai':    {'base': 25000, 'factor': 1.8},
        'Delhi':     {'base': 18000, 'factor': 1.5},
        'Bangalore': {'base': 12000, 'factor': 1.6},
        'Hyderabad': {'base': 8000,  'factor': 1.4},
        'Pune':      {'base': 7500,  'factor': 1.3},
        'Chennai':   {'base': 7000,  'factor': 1.2},
        'Kolkata':   {'base': 5500,  'factor': 1.1},
        'Bhubaneswar':{'base': 3500, 'factor': 1.0}
    }

    localities = {
        'Mumbai':    ['Bandra', 'Andheri', 'Powai',
                      'Thane', 'Navi Mumbai', 'Borivali'],
        'Delhi':     ['Dwarka', 'Rohini', 'Saket',
                      'Vasant Kunj', 'Noida', 'Gurgaon'],
        'Bangalore': ['Whitefield', 'Koramangala',
                      'Indiranagar', 'HSR Layout',
                      'Electronic City', 'Marathahalli'],
        'Hyderabad': ['Hitech City', 'Gachibowli',
                      'Jubilee Hills', 'Madhapur',
                      'Kondapur', 'Banjara Hills'],
        'Pune':      ['Hinjewadi', 'Wakad', 'Kharadi',
                      'Viman Nagar', 'Baner', 'Hadapsar'],
        'Chennai':   ['Velachery', 'Anna Nagar',
                      'OMR', 'Porur', 'Adyar', 'T Nagar'],
        'Kolkata':   ['Salt Lake', 'Rajarhat',
                      'New Town', 'Ballygunge',
                      'Park Street', 'Howrah'],
        'Bhubaneswar':['Patia', 'Nayapalli',
                       'Saheed Nagar', 'Chandrasekharpur',
                       'Jaydev Vihar', 'Khandagiri']
    }

    property_types = ['Apartment', 'Villa',
                      'Independent House',
                      'Studio', 'Penthouse']
    furnishing     = ['Furnished', 'Semi-Furnished',
                      'Unfurnished']
    facing         = ['East', 'West',
                      'North', 'South']

    rows = []
    for _ in range(800):
        city     = np.random.choice(
            list(cities.keys()))
        locality = np.random.choice(
            localities[city])
        city_cfg = cities[city]

        prop_type  = np.random.choice(
            property_types,
            p=[0.5, 0.15, 0.2, 0.1, 0.05])
        bhk        = np.random.choice(
            [1, 2, 3, 4],
            p=[0.15, 0.40, 0.35, 0.10])
        area       = bhk * np.random.uniform(
            400, 700)
        floor_num  = np.random.randint(0, 25)
        total_floor = floor_num + \
            np.random.randint(1, 10)
        age        = np.random.randint(0, 20)
        furnished_type = np.random.choice(
            furnishing)
        facing_dir = np.random.choice(facing)
        parking    = np.random.choice(
            [0, 1, 2])
        amenities  = np.random.randint(3, 15)

        # Price calculation
        base_price = city_cfg['base']
        price_psf  = base_price * \
            np.random.uniform(0.8, 1.2)

        # Adjustments
        if prop_type == 'Villa':
            price_psf *= 1.4
        elif prop_type == 'Penthouse':
            price_psf *= 1.6
        elif prop_type == 'Studio':
            price_psf *= 0.85

        if furnished_type == 'Furnished':
            price_psf *= 1.15
        elif furnished_type == 'Unfurnished':
            price_psf *= 0.90

        if floor_num > 10:
            price_psf *= 1.1
        if age > 10:
            price_psf *= 0.85
        if facing_dir in ['East', 'North']:
            price_psf *= 1.05

        price_psf *= city_cfg['factor']
        total_price = int(
            price_psf * area / 1000) * 1000

        rows.append({
            'city':         city,
            'locality':     locality,
            'property_type':prop_type,
            'bhk':          bhk,
            'area_sqft':    int(area),
            'floor':        floor_num,
            'total_floors': total_floor,
            'age_years':    age,
            'furnishing':   furnished_type,
            'facing':       facing_dir,
            'parking':      parking,
            'amenities':    amenities,
            'price':        total_price,
            'price_psf':    int(price_psf)
        })

    return pd.DataFrame(rows)

df = generate_data()

# Train ML model
@st.cache_resource
def train_model(df):
    le_city     = LabelEncoder()
    le_locality = LabelEncoder()
    le_type     = LabelEncoder()
    le_furnish  = LabelEncoder()
    le_facing   = LabelEncoder()

    df_ml = df.copy()
    df_ml['city_enc']     = le_city.fit_transform(
        df_ml['city'])
    df_ml['locality_enc'] = le_locality\
        .fit_transform(df_ml['locality'])
    df_ml['type_enc']     = le_type.fit_transform(
        df_ml['property_type'])
    df_ml['furnish_enc']  = le_furnish\
        .fit_transform(df_ml['furnishing'])
    df_ml['facing_enc']   = le_facing\
        .fit_transform(df_ml['facing'])

    features = [
        'city_enc', 'locality_enc',
        'type_enc', 'bhk', 'area_sqft',
        'floor', 'total_floors', 'age_years',
        'furnish_enc', 'facing_enc',
        'parking', 'amenities'
    ]
    X = df_ml[features]
    y = df_ml['price']

    X_train, X_test, y_train, y_test = \
        train_test_split(
            X, y, test_size=0.2,
            random_state=42)

    model = GradientBoostingRegressor(
        n_estimators=150,
        max_depth=5,
        random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)

    encoders = {
        'city':     le_city,
        'locality': le_locality,
        'type':     le_type,
        'furnish':  le_furnish,
        'facing':   le_facing
    }
    return model, encoders, features, mae, r2

model, encoders, features, mae, r2 = \
    train_model(df)

# Sidebar filters
st.sidebar.header("🔍 Filters")
city_filter = st.sidebar.multiselect(
    "City:",
    df['city'].unique(),
    default=df['city'].unique()
)
type_filter = st.sidebar.multiselect(
    "Property Type:",
    df['property_type'].unique(),
    default=df['property_type'].unique()
)
bhk_filter = st.sidebar.multiselect(
    "BHK:",
    sorted(df['bhk'].unique()),
    default=sorted(df['bhk'].unique())
)

filtered = df[
    (df['city'].isin(city_filter)) &
    (df['property_type'].isin(type_filter)) &
    (df['bhk'].isin(bhk_filter))
].copy()

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Market Overview",
    "🏙️ City Analysis",
    "📈 Price Trends",
    "🔮 Price Predictor",
    "📋 Listings"
])

# Tab 1 — Overview
with tab1:
    st.markdown("### 📊 Market Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Listings",
              f"{len(filtered):,}")
    c2.metric("Avg Price",
              f"₹{filtered['price'].mean()/1e7:.2f} Cr")
    c3.metric("Avg Area",
              f"{filtered['area_sqft'].mean():.0f} sqft")
    c4.metric("Avg Price/sqft",
              f"₹{filtered['price_psf'].mean():,.0f}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        city_avg = filtered.groupby(
            'city')['price'].median()\
            .sort_values(ascending=False) / 1e7

        fig = px.bar(
            x=city_avg.index,
            y=city_avg.values,
            title='Median Property Price by City (₹ Cr)',
            color=city_avg.values,
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(
            height=350,
            template='plotly_white',
            yaxis_title='Median Price (₹ Crores)',
            xaxis_title='City'
        )
        st.plotly_chart(fig,
                        use_container_width=True)

    with col2:
        type_counts = filtered[
            'property_type'].value_counts()
        fig2 = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            title='Listings by Property Type',
            color_discrete_sequence=
                px.colors.qualitative.Set2
        )
        fig2.update_layout(height=350)
        st.plotly_chart(fig2,
                        use_container_width=True)

    # BHK vs price
    bhk_price = filtered.groupby(
        'bhk')['price'].median() / 1e7
    fig3 = px.bar(
        x=[f"{b} BHK"
           for b in bhk_price.index],
        y=bhk_price.values,
        title='Median Price by BHK Config (₹ Cr)',
        color=bhk_price.values,
        color_continuous_scale='Blues'
    )
    fig3.update_layout(
        height=300,
        template='plotly_white',
        yaxis_title='Median Price (₹ Cr)'
    )
    st.plotly_chart(fig3,
                    use_container_width=True)

# Tab 2 — City Analysis
with tab2:
    st.markdown("### 🏙️ City Deep Dive")

    selected_city = st.selectbox(
        "Select city:",
        df['city'].unique()
    )
    city_df = filtered[
        filtered['city'] == selected_city]

    if len(city_df) > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Listings",
                  len(city_df))
        c2.metric("Avg Price",
                  f"₹{city_df['price'].mean()/1e7:.2f} Cr")
        c3.metric("Min Price",
                  f"₹{city_df['price'].min()/1e7:.2f} Cr")
        c4.metric("Max Price",
                  f"₹{city_df['price'].max()/1e7:.2f} Cr")

        col1, col2 = st.columns(2)

        with col1:
            locality_price = city_df.groupby(
                'locality')['price'].median()\
                .sort_values(ascending=False) / 1e7

            fig4 = px.bar(
                x=locality_price.values,
                y=locality_price.index,
                orientation='h',
                title=f'Price by Locality in '
                      f'{selected_city} (₹ Cr)',
                color=locality_price.values,
                color_continuous_scale='Oranges'
            )
            fig4.update_layout(
                height=400,
                template='plotly_white',
                xaxis_title='Median Price (₹ Cr)'
            )
            st.plotly_chart(
                fig4,
                use_container_width=True)

        with col2:
            fig5 = px.box(
                city_df,
                x='bhk',
                y=city_df['price'] / 1e7,
                color='bhk',
                title=f'Price Distribution by '
                      f'BHK in {selected_city}',
                labels={'y': 'Price (₹ Cr)',
                        'x': 'BHK'}
            )
            fig5.update_layout(
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(
                fig5,
                use_container_width=True)

        # Area vs price scatter
        fig6 = px.scatter(
            city_df,
            x='area_sqft',
            y=city_df['price'] / 1e7,
            color='property_type',
            size='bhk',
            title=f'Area vs Price — {selected_city}',
            labels={
                'area_sqft': 'Area (sqft)',
                'y': 'Price (₹ Cr)'
            }
        )
        fig6.update_layout(
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig6,
                        use_container_width=True)

# Tab 3 — Price Trends
with tab3:
    st.markdown("### 📈 Price Analysis")

    col1, col2 = st.columns(2)

    with col1:
        # Furnishing impact
        furnish_price = filtered.groupby(
            'furnishing')['price'].median() / 1e7
        fig7 = px.bar(
            x=furnish_price.index,
            y=furnish_price.values,
            title='Price by Furnishing Type (₹ Cr)',
            color=furnish_price.values,
            color_continuous_scale='Greens'
        )
        fig7.update_layout(
            height=350,
            template='plotly_white',
            yaxis_title='Median Price (₹ Cr)'
        )
        st.plotly_chart(fig7,
                        use_container_width=True)

    with col2:
        # Age impact
        filtered['age_group'] = pd.cut(
            filtered['age_years'],
            bins=[0, 2, 5, 10, 15, 20],
            labels=['0-2 yrs', '3-5 yrs',
                    '6-10 yrs', '11-15 yrs',
                    '15+ yrs']
        )
        age_price = filtered.groupby(
            'age_group', observed=True
        )['price'].median() / 1e7

        fig8 = px.line(
            x=age_price.index.astype(str),
            y=age_price.values,
            title='Price vs Property Age (₹ Cr)',
            markers=True
        )
        fig8.update_layout(
            height=350,
            template='plotly_white',
            yaxis_title='Median Price (₹ Cr)',
            xaxis_title='Age Group'
        )
        st.plotly_chart(fig8,
                        use_container_width=True)

    # Price per sqft heatmap
    st.markdown("#### 🔥 Price/sqft Heatmap")
    pivot = filtered.pivot_table(
        values='price_psf',
        index='city',
        columns='property_type',
        aggfunc='median',
        fill_value=0
    )
    fig9 = px.imshow(
        pivot,
        title='Median Price/sqft: City × Type',
        color_continuous_scale='RdYlGn',
        labels=dict(color='₹/sqft')
    )
    fig9.update_layout(
        height=350,
        template='plotly_white'
    )
    st.plotly_chart(fig9,
                    use_container_width=True)

# Tab 4 — Predictor
with tab4:
    st.markdown("### 🔮 Property Price Predictor")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📍 Location")
        pred_city = st.selectbox(
            "City:", df['city'].unique())
        pred_locality = st.selectbox(
            "Locality:",
            df[df['city'] == pred_city
               ]['locality'].unique()
        )

    with col2:
        st.markdown("#### 🏠 Property")
        pred_type = st.selectbox(
            "Property Type:",
            df['property_type'].unique()
        )
        pred_bhk  = st.selectbox(
            "BHK:", [1, 2, 3, 4])
        pred_area = st.number_input(
            "Area (sqft):",
            min_value=200,
            max_value=5000,
            value=1000,
            step=50
        )

    with col3:
        st.markdown("#### 📋 Details")
        pred_floor     = st.slider(
            "Floor:", 0, 30, 5)
        pred_floors    = st.slider(
            "Total Floors:", 1, 40, 15)
        pred_age       = st.slider(
            "Age (years):", 0, 20, 3)
        pred_furnish   = st.selectbox(
            "Furnishing:",
            df['furnishing'].unique()
        )
        pred_facing    = st.selectbox(
            "Facing:", df['facing'].unique())
        pred_parking   = st.selectbox(
            "Parking Spots:", [0, 1, 2])
        pred_amenities = st.slider(
            "Amenities (count):", 1, 15, 8)

    if st.button("🔮 Predict Price",
                 type="primary"):
        try:
            city_enc = encoders['city']\
                .transform([pred_city])[0]
            loc_enc  = encoders['locality']\
                .transform([pred_locality])[0]
            type_enc = encoders['type']\
                .transform([pred_type])[0]
            fur_enc  = encoders['furnish']\
                .transform([pred_furnish])[0]
            fac_enc  = encoders['facing']\
                .transform([pred_facing])[0]

            input_data = [[
                city_enc, loc_enc,
                type_enc, pred_bhk,
                pred_area, pred_floor,
                pred_floors, pred_age,
                fur_enc, fac_enc,
                pred_parking, pred_amenities
            ]]

            predicted = model.predict(
                input_data)[0]
            price_psf  = predicted / pred_area

            st.markdown("---")
            st.markdown(
                f"<h2 style='color:#2ecc71;"
                f"text-align:center'>"
                f"🏠 Estimated Price: "
                f"₹{predicted/1e7:.2f} Crores"
                f"</h2>",
                unsafe_allow_html=True
            )

            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Estimated Price",
                f"₹{predicted/1e7:.2f} Cr")
            c2.metric(
                "Price per sqft",
                f"₹{price_psf:,.0f}")
            c3.metric(
                "EMI (20yr, 8.5%)",
                f"₹{predicted*0.00868/1000:.0f}K/mo")

            # Price range
            low  = predicted * 0.9
            high = predicted * 1.1
            st.info(
                f"📊 Estimated range: "
                f"₹{low/1e7:.2f} Cr — "
                f"₹{high/1e7:.2f} Cr")

            # Model info
            st.caption(
                f"Model R²: {r2:.3f} | "
                f"MAE: ₹{mae/1e5:.1f} Lakhs")

        except Exception as e:
            st.error(f"Prediction error: {e}")

# Tab 5 — Listings
with tab5:
    st.markdown("### 📋 Property Listings")

    sort_col = st.selectbox(
        "Sort by:",
        ['price', 'area_sqft',
         'price_psf', 'age_years']
    )
    sort_asc = st.checkbox(
        "Ascending", value=True)

    display = filtered.sort_values(
        sort_col,
        ascending=sort_asc
    ).head(50).copy()

    display['price_cr'] = (
        display['price'] / 1e7).round(2)
    display['area_sqft'] = \
        display['area_sqft'].astype(int)

    show_cols = [
        'city', 'locality',
        'property_type', 'bhk',
        'area_sqft', 'price_cr',
        'price_psf', 'furnishing',
        'age_years'
    ]
    display_renamed = display[
        show_cols].copy()
    display_renamed.columns = [
        'City', 'Locality', 'Type',
        'BHK', 'Area (sqft)',
        'Price (₹ Cr)', 'Price/sqft',
        'Furnishing', 'Age (yrs)'
    ]
    st.dataframe(
        display_renamed,
        use_container_width=True,
        hide_index=True)

    csv = display_renamed.to_csv(index=False)
    st.download_button(
        "⬇️ Download Listings",
        csv,
        "property_listings.csv",
        "text/csv"
    )

st.markdown("---")
st.markdown(
    "Built by **Jyotiraditya** | "
    "Real Estate Price Analyzer | "
    "Indian Property Market Analysis"
)