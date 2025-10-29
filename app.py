"""Streamlit app to run EDA, train multiple classifiers, compare and save best model."""
import streamlit as st
import pandas as pd
import os
from src.eda import quick_overview, plot_histograms, plot_correlation, pairplot_sample
from src.utils import load_csv, basic_preprocess, split_X_y
from src.models import train_and_compare, pick_and_save_best
from joblib import load


st.set_page_config(page_title='ML Mini Project', layout='wide')

st.title('ML Mini Project — Classification Toolkit')

col1, col2 = st.columns([1, 3])

with col1:
    st.header('Data')
    uploaded = st.file_uploader('Upload CSV', type=['csv'])
    use_example = st.checkbox('Use iris example dataset')

    if uploaded is not None:
        df = load_csv(uploaded)
    elif use_example:
        from sklearn.datasets import load_iris
        data = load_iris()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
    else:
        st.info('Upload a CSV or check the example to get started')
        df = None

    if df is not None:
        st.write('Data snapshot:')
        st.dataframe(df.head())

        if st.checkbox('Run basic preprocessing'):
            df = basic_preprocess(df)
            st.write('After preprocess:')
            st.dataframe(df.head())

        all_cols = df.columns.tolist()
        target = st.selectbox('Select target column', all_cols, index=len(all_cols)-1 if len(all_cols)>0 else 0)
        test_size = st.slider('Test size fraction', min_value=0.1, max_value=0.5, value=0.2)
        n_jobs = st.number_input('n_jobs for GridSearchCV (1 or -1)', value=1, step=1)

with col2:
    if df is not None:
        st.header('EDA')
        overview = quick_overview(df)
        st.subheader('Overview')
        st.write('Shape:', overview['shape'])
        st.write('Dtypes:')
        st.write(overview['dtypes'])
        st.write('Missing values:')
        st.write(overview['missing'])

        if st.button('Show histograms'):
            plt = plot_histograms(df)
            if plt:
                st.pyplot(plt)

        if st.button('Show correlation'):
            plt = plot_correlation(df)
            if plt:
                st.pyplot(plt)

        if st.button('Pairplot sample'):
            g = pairplot_sample(df, hue=target if df[target].nunique()<=10 else None)
            if g:
                st.pyplot(g.fig)

        if st.button('Train and compare models'):
            X, y = split_X_y(df, target)
            with st.spinner('Training multiple models (may take some time)...'):
                results, best_models = train_and_compare(X, y, test_size=test_size, n_jobs=n_jobs)

            # show comparison
            comp = [(k, v['accuracy']) for k, v in results.items()]
            comp_df = pd.DataFrame(comp, columns=['model', 'accuracy']).sort_values('accuracy', ascending=False)
            st.subheader('Model comparison')
            st.dataframe(comp_df)

            best_path = pick_and_save_best(results, best_models, save_path='models/best_model.joblib')
            st.success(f'Best model saved to {best_path}')

            if st.button('Download best model'):
                with open(best_path, 'rb') as f:
                    st.download_button('Download model (joblib)', f, file_name=os.path.basename(best_path))

    else:
        st.info('No data loaded yet')
