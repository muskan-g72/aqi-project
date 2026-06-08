import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_and_preprocess_data(filepath):

    data = pd.read_csv(filepath)

    selected_columns = [
        'PM2.5', 'PM10', 'NO2',
        'CO', 'SO2', 'O3', 'AQI'
    ]

    data = data[selected_columns]

    # Remove rows where CO = 0
    data = data[data['CO'] != 0]

    # Fill missing values
    data = data.fillna(data.median())

    # Feature Engineering
    data['Total_Pollution'] = (
        data['PM2.5'] +
        data['PM10'] +
        data['NO2'] +
        data['CO'] +
        data['SO2'] +
        data['O3']
    )

    data['PM_Ratio'] = data['PM2.5'] / (data['PM10'] + 1)

    data['Gas_Index'] = (
        data['NO2'] +
        data['CO'] +
        data['SO2'] +
        data['O3']
    )

    X = data[
        [
            'PM2.5',
            'PM10',
            'NO2',
            'CO',
            'SO2',
            'O3',
            'Total_Pollution',
            'PM_Ratio',
            'Gas_Index'
        ]
    ]

    y = data['AQI']

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled,
        y,
        test_size=0.3,
        random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        scaler,
        X.columns
    )