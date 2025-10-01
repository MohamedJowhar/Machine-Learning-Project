import json
import joblib
import pandas as pd
CURRENT_YEAR = 2025
Train_Cols=json.load(open("Models/Train_cols.json"))
Scaler=joblib.load("Models/House_Scaler.pkl")

print(Scaler.feature_names_in_)
def prepare_features_from_raw(record):
    size = float(record.get("Size_sqft", 0.0))
    beds = float(record.get("Bedrooms", 0.0))
    baths = float(record.get("Bathrooms", 0.0))
    year = int(record.get("YearBuilt", CURRENT_YEAR))
    loc = str(record.get("Location", "City"))
    house_age = CURRENT_YEAR - year
    rooms_per_1000 = ((beds + baths) / (size / 1000.0)) if size else 0.0
    size_per_bedroom = (size / beds) if beds else 0.0
    is_city = 1 if loc.lower() == "city" else 0

    row = {col: 0.0 for col in Train_Cols}
    for name, val in [
        ("Size_sqft", size),
        ("Bedrooms", beds),
        ("Bathrooms", baths),
        ("YearBuilt", year),
        ("HouseAge", house_age),
        ("Rooms_per_1000sqft", rooms_per_1000),
        ("Size_per_Bedroom", size_per_bedroom),
        ("Is_City", is_city),
    ]:
        if name in row:
            row[name] = float(val)
    loc_col = f"Location_{loc}"
    if loc_col in row:
        row[loc_col] = 1.0
        df_one = pd.DataFrame([row], columns=Train_Cols)

        if hasattr(Scaler, "feature_names_in_"):
         cols_to_scale = list(Scaler.feature_names_in_)
         df_one[cols_to_scale] = Scaler.transform(df_one[cols_to_scale])

    return df_one
