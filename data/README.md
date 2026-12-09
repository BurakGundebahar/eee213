# Data

## ccpp.csv — Combined Cycle Power Plant

- **Source:** P. Tüfekci and H. Kaya, *Combined Cycle Power Plant*, UCI Machine Learning Repository, 2014. https://doi.org/10.24432/C5002N
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Target:** `PE`, net hourly electrical energy output of the plant [MW]
- **Features:** `AT` ambient temperature [degC], `V` exhaust vacuum [cm Hg], `AP` ambient pressure [mbar], `RH` relative humidity [%]
- **Size:** 9,568 hourly rows, plant at full load
- **Split used in this project:** training set = first 7,654 rows, test set = last 1,914 rows (see `lab/w09.py`)
