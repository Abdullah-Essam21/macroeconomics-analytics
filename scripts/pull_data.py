import wbgapi as wb
import pandas as pd

# 1. Define the target countries
countries = [
    'EGY',  # Egypt
    'SAU',  # Saudi Arabia
    'ARE',  # United Arab Emirates
    'QAT',  # Qatar
    'KWT',  # Kuwait
    'OMN',  # Oman
    'BHR',  # Bahrain
    'JOR',  # Jordan
    'LBN',  # Lebanon
    'TUR',  # Turkey
    'JPN',  # Japan
    'KOR'   # South Korea
]

# 2. Add the Exchange Rate Indicator (PA.NUS.FCRF)
indicators = {
    'NY.GDP.MKTP.KD.ZG': 'GDP_Growth_%',
    'FP.CPI.TOTL.ZG': 'Inflation_%',
    'SP.POP.TOTL': 'Population',
    'NY.GDP.PCAP.CD': 'GDP_per_Capita_USD', 
    'DT.DOD.DECT.CD': 'Total_External_Debt_USD',
    'PA.NUS.FCRF': 'Exchange_Rate_LCU_per_USD'  # <-- Added Currency Indicator
}

print("Fetching Multi-Country Yearly Data including Exchange Rates, Gdp Growth and more...")

# 3. Pull data from World Bank 
df = wb.data.DataFrame(indicators.keys(), countries, time=range(1960, 2026), numericTimeKeys=True)

# 4. Data Engineering: Reshaping into "Tidy" Format
df.index.names = ['Country_Code', 'Indicator_Code']

df_long = df.stack().reset_index()
df_long.columns = ['Country_Code', 'Indicator_Code', 'Year', 'Value']

df_pivot = df_long.pivot(index=['Country_Code', 'Year'], columns='Indicator_Code', values='Value')

df_pivot = df_pivot.rename(columns=indicators)
df_pivot.reset_index(inplace=True)

# 5. Map Country Names
country_map = {
    'EGY': 'Egypt', 'SAU': 'Saudi Arabia', 'ARE': 'United Arab Emirates', 
    'QAT': 'Qatar', 'KWT': 'Kuwait', 'OMN': 'Oman', 'BHR': 'Bahrain', 
    'JOR': 'Jordan', 'LBN': 'Lebanon', 'TUR': 'Turkey', 
    'JPN': 'Japan', 'KOR': 'South Korea'
}
df_pivot.insert(1, 'Country_Name', df_pivot['Country_Code'].map(country_map))

# 6. Export directly to CSV
file_name = 'data/cross_country_macro_yearly_with_currency.csv'
df_pivot.to_csv(file_name, index=False)

print(f"Success! Data saved as '{file_name}'.")