def classify_aqi(aqi_value: float) -> str:
    if aqi_value <= 50:
        return "Good (Air quality is satisfactory)"
    elif aqi_value <= 100:
        return "Moderate (Acceptable but may cause minor discomfort)"
    elif aqi_value <= 200:
        return "Unhealthy for Sensitive Groups"
    elif aqi_value <= 300:
        return "Poor (Health effects possible for everyone)"
    elif aqi_value <= 400:
        return "Very Poor (Health warning, serious discomfort)"
    else:
        return "Severe / Hazardous (Serious health effects, avoid outdoor exposure)"
