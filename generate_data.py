import numpy as np
import pandas as pd


def create_solar_dataset(filename="solar_data.csv", hours=43800):
  np.random.seed(42)
  timestamps = pd.date_range(start="2021-01-01 00:00:00", periods=hours, freq="h")

  hour = timestamps.hour.values
  month = timestamps.month.values

  # Solar elevation simulation (daytime between 6 AM and 6 PM)
  solar_angle = np.sin(np.pi * (hour - 6) / 12)
  solar_angle = np.clip(solar_angle, 0, None)
  seasonal_factor = 1.0 + 0.15 * np.cos(2 * np.pi * (month - 6) / 12)

  cloud_cover = np.clip(np.random.beta(2, 3, hours) * 100, 0, 100)
  clear_sky_factor = 1 - (cloud_cover / 120.0)

  ghi = np.round(
      1000 * solar_angle * seasonal_factor * clear_sky_factor
      + np.random.normal(0, 15, hours),
      2,
  )
  ghi = np.where((hour < 6) | (hour > 18), 0.0, np.clip(ghi, 0, 1100))

  dni = np.round(ghi * np.random.uniform(0.65, 0.85, hours), 2)
  dhi = np.round(np.maximum(0, ghi - dni * 0.7), 2)

  ambient_temp = np.round(
      26 + 6 * np.sin(np.pi * (hour - 8) / 12) + np.random.normal(0, 1.2, hours),
      2,
  )
  module_temp = np.round(
      ambient_temp + (ghi / 1000.0) * 22 + np.random.normal(0, 1.0, hours), 2
  )
  humidity = np.clip(
      np.round(
          75
          - 20 * np.sin(np.pi * (hour - 8) / 12)
          + (cloud_cover * 0.15)
          + np.random.normal(0, 3, hours),
          2,
      ),
      25,
      100,
  )
  wind_speed = np.clip(np.round(np.random.gamma(2.5, 1.2, hours), 2), 0.2, 15.0)
  pressure = np.round(1012 + np.random.normal(0, 3.5, hours), 2)

  # Non-linear Power Output (kW) with thermal derating when Module_Temp > 25C
  temp_loss = np.where(module_temp > 25, 1 - 0.004 * (module_temp - 25), 1.0)
  power_output = np.round(
      (ghi * 0.48 * temp_loss) + np.random.normal(0, 8, hours), 2
  )
  power_output = np.where(ghi == 0, 0.0, np.clip(power_output, 0, 550))

  df = pd.DataFrame({
      "Timestamp": timestamps,
      "GHI": ghi,
      "DNI": dni,
      "DHI": dhi,
      "Ambient_Temp": ambient_temp,
      "Module_Temp": module_temp,
      "Humidity": humidity,
      "Cloud_Cover": np.round(cloud_cover, 2),
      "Wind_Speed": wind_speed,
      "Pressure": pressure,
      "Power_Output": power_output,
  })

  # Inject minor missing values to demonstrate Stage 2 interpolation
  df.loc[100:102, "GHI"] = np.nan
  df.loc[505, "Humidity"] = np.nan

  df.to_csv(filename, index=False)
  print(f"[SUCCESS] Generated '{filename}' with {len(df)} hourly records.")


if __name__ == "__main__":
  create_solar_dataset()
