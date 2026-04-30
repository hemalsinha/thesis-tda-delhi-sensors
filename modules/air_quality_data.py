"""
Air Quality Data Acquisition Module

Fetches and preprocesses Indian air quality sensor data from open sources.
This module treats sensor networks as spatial point clouds for TDA analysis.

Mathematical Context:
- Each sensor is a point in R³: (latitude, longitude, pollution_value)
- Or in R²: (latitude, longitude) with pollution as node attribute
- We'll build metric spaces from these points for Vietoris-Rips complex construction

UPDATE (2026): OpenAQ now uses v3 API with required authentication.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import requests
import json

DATA_DIR = os.path.join(os.path.dirname(__file__), '../data')
AQ_DIR = os.path.join(DATA_DIR, 'air_quality')


class IndianAirQualityData:
    """
    Handles Indian air quality sensor data acquisition and preprocessing.
    
    Data Sources:
    1. OpenAQ API v3 - Global air quality data including India (requires API key)
    2. Alternative: Pre-loaded sample data for demonstration
    
    To get an OpenAQ API key:
    1. Visit: https://explore.openaq.org/register
    2. Register for a free account
    3. Copy your API key from account settings
    4. Pass it to this class: IndianAirQualityData(api_key='your-key')
    """
    
    def __init__(self, api_key=None):
        self.data = None
        self.sensor_locations = None
        self.api_key = api_key or os.environ.get('OPENAQ_API_KEY')
        self.base_url = "https://api.openaq.org/v3"
        os.makedirs(AQ_DIR, exist_ok=True)
        
        if not self.api_key:
            print("⚠️  WARNING: No OpenAQ API key provided.")
            print("   OpenAQ v3 requires authentication.")
            print("   To get a free API key:")
            print("   1. Visit: https://explore.openaq.org/register")
            print("   2. Register and get your API key")
            print("   3. Use: aq = IndianAirQualityData(api_key='your-key')")
            print("   OR set environment variable: export OPENAQ_API_KEY='your-key'")
            print("\n   For now, we'll use sample data or alternative sources.\n")
    
    def fetch_locations(self, country='IN', city=None, limit=1000):
        """
        Fetch sensor locations (monitoring stations) in India.
        
        Parameters:
        - country: Country code (default 'IN' for India)
        - city: Specific city name (e.g., 'Delhi', 'Mumbai')
        - limit: Maximum number of locations
        
        Returns:
        - DataFrame with sensor locations and metadata
        """
        print(f"Fetching air quality monitoring locations in India...")
        
        # If no API key, use sample data
        if not self.api_key:
            print("⚠️  No API key available. Using sample data...")
            return self._load_sample_locations(city=city)
        
        # Use OpenAQ v3 API
        params = {'limit': limit}
        if country:
            params['countries'] = country  # v3 uses 'countries' (plural)
        if city:
            params['cities'] = city  # v3 uses 'cities' (plural)
        
        headers = {'X-API-Key': self.api_key}
        
        try:
            response = requests.get(f"{self.base_url}/locations", 
                                   params=params, 
                                   headers=headers)
            response.raise_for_status()
            data = response.json()
            
            if 'results' not in data:
                print("No results found in API response.")
                return self._load_sample_locations(city=city)
            
            locations = []
            for loc in data['results']:
                # v3 API has different structure
                coords = loc.get('coordinates', {})
                locations.append({
                    'location_id': loc.get('id'),
                    'name': loc.get('name'),
                    'city': loc.get('city'),
                    'country': loc.get('country', {}).get('code', country),
                    'latitude': coords.get('latitude'),
                    'longitude': coords.get('longitude'),
                    'parameters': ','.join([str(p.get('id', '')) for p in loc.get('parameters', [])]),
                    'is_mobile': loc.get('isMobile', False),
                    'sensor_type': loc.get('sensorType', 'unknown')
                })
            
            self.sensor_locations = pd.DataFrame(locations)
            # Remove rows with missing coordinates
            self.sensor_locations = self.sensor_locations.dropna(subset=['latitude', 'longitude'])
            
            print(f"✓ Found {len(self.sensor_locations)} monitoring locations")
            
            # Save to file
            save_path = os.path.join(AQ_DIR, f'sensor_locations_{country}.csv')
            self.sensor_locations.to_csv(save_path, index=False)
            print(f"✓ Saved to: {save_path}")
            
            return self.sensor_locations
            
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                print(f"❌ Authentication failed. Invalid API key.")
                print(f"   Get a free API key at: https://explore.openaq.org/register")
            else:
                print(f"❌ HTTP Error: {e}")
            print("   Using sample data instead...")
            return self._load_sample_locations(city=city)
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching data: {e}")
            print("   Using sample data instead...")
            return self._load_sample_locations(city=city)
    
    def _load_sample_locations(self, city='Delhi'):
        """
        Generate sample sensor locations for demonstration purposes.
        
        This creates realistic sensor data for Delhi based on typical
        monitoring station distributions in Indian cities.
        """
        print(f"📊 Generating sample sensor locations for {city}...")
        
        # Delhi approximate bounds: lat 28.4-28.9, lon 76.8-77.3
        if city and 'Delhi' in city:
            lat_center, lon_center = 28.6139, 77.2090
            lat_range, lon_range = 0.25, 0.25
            n_sensors = 35
        elif city and 'Mumbai' in city:
            lat_center, lon_center = 19.0760, 72.8777
            lat_range, lon_range = 0.20, 0.15
            n_sensors = 30
        else:  # Default to Delhi
            lat_center, lon_center = 28.6139, 77.2090
            lat_range, lon_range = 0.25, 0.25
            n_sensors = 35
        
        # Generate sensor locations with some clustering (realistic)
        np.random.seed(42)  # Reproducible
        
        # Create clusters
        n_clusters = 5
        sensors = []
        sensors_per_cluster = n_sensors // n_clusters
        
        for i in range(n_clusters):
            # Cluster center
            cluster_lat = lat_center + np.random.uniform(-lat_range*0.8, lat_range*0.8)
            cluster_lon = lon_center + np.random.uniform(-lon_range*0.8, lon_range*0.8)
            
            # Sensors around cluster
            for j in range(sensors_per_cluster):
                sensors.append({
                    'location_id': f'sample_{i}_{j}',
                    'name': f'Station_{i}_{j}',
                    'city': city,
                    'country': 'IN',
                    'latitude': cluster_lat + np.random.normal(0, lat_range*0.1),
                    'longitude': cluster_lon + np.random.normal(0, lon_range*0.1),
                    'parameters': 'pm25,pm10,o3',
                    'is_mobile': False,
                    'sensor_type': 'reference'
                })
        
        self.sensor_locations = pd.DataFrame(sensors)
        
        # Save sample data
        save_path = os.path.join(AQ_DIR, f'sample_sensor_locations_{city}.csv')
        self.sensor_locations.to_csv(save_path, index=False)
        print(f"✓ Generated {len(self.sensor_locations)} sample sensor locations")
        print(f"✓ Saved to: {save_path}")
        print(f"   (Note: This is synthetic data for demonstration)")
        
        return self.sensor_locations
    
    def _generate_sample_measurements(self, city='Delhi', parameter='pm25'):
        """
        Generate realistic sample measurements for demonstration.
        
        Measurements include spatial variation and temporal patterns.
        """
        print(f"📊 Generating sample measurements for {city}...")
        
        if self.sensor_locations is None:
            self._load_sample_locations(city=city)
        
        # Generate measurements for past 7 days
        dates = pd.date_range(end=datetime.utcnow(), periods=7*24, freq='H')
        
        measurements = []
        for _, sensor in self.sensor_locations.iterrows():
            # Base pollution level varies by location
            base_pollution = 50 + np.random.uniform(-20, 30)
            
            # Add time-of-day pattern (higher during day)
            for date in dates:
                hour_factor = 1.0 + 0.3 * np.sin((date.hour - 6) * np.pi / 12)
                noise = np.random.normal(0, 10)
                value = max(5, base_pollution * hour_factor + noise)
                
                measurements.append({
                    'location_id': sensor['location_id'],
                    'location': sensor['name'],
                    'city': sensor['city'],
                    'parameter': parameter,
                    'value': value,
                    'unit': 'µg/m³',
                    'date': date,
                    'latitude': sensor['latitude'],
                    'longitude': sensor['longitude']
                })
        
        self.data = pd.DataFrame(measurements)
        
        # Save sample data
        save_path = os.path.join(AQ_DIR, f'sample_measurements_{city}_{parameter}.csv')
        self.data.to_csv(save_path, index=False)
        print(f"✓ Generated {len(self.data)} sample measurements")
        print(f"  Date range: {self.data['date'].min()} to {self.data['date'].max()}")
        print(f"  Unique sensors: {self.data['location'].nunique()}")
        print(f"  Value range: {self.data['value'].min():.2f} - {self.data['value'].max():.2f} {self.data['unit'].iloc[0]}")
        print(f"✓ Saved to: {save_path}")
        print(f"   (Note: This is synthetic data for demonstration)")
        
        return self.data
    
    def fetch_measurements(self, city='Delhi', parameter='pm25', 
                          date_from=None, date_to=None, limit=10000):
        """
        Fetch actual pollution measurements for a specific city and time period.
        
        Parameters:
        - city: City name (e.g., 'Delhi', 'Mumbai', 'Bangalore')
        - parameter: Pollutant parameter ('pm25', 'pm10', 'o3', 'no2', etc.)
        - date_from: Start date (datetime object or string 'YYYY-MM-DD')
        - date_to: End date
        - limit: Maximum number of measurements
        
        Returns:
        - DataFrame with measurements including sensor locations
        """
        print(f"Fetching {parameter.upper()} measurements for {city}...")
        
        # If no API key, use sample data
        if not self.api_key:
            print("⚠️  No API key available. Using sample data...")
            return self._generate_sample_measurements(city=city, parameter=parameter)
        
        # Default: last 7 days
        if date_to is None:
            date_to = datetime.utcnow()
        if date_from is None:
            date_from = date_to - timedelta(days=7)
        
        # Format dates
        if isinstance(date_from, str):
            date_from = datetime.strptime(date_from, '%Y-%m-%d')
        if isinstance(date_to, str):
            date_to = datetime.strptime(date_to, '%Y-%m-%d')
        
        # OpenAQ v3 API
        params = {
            'limit': limit,
            'cities': city,
            'parameters_id': 2 if parameter == 'pm25' else 1,  # 2=PM2.5, 1=PM10
            'date_from': date_from.strftime('%Y-%m-%d'),
            'date_to': date_to.strftime('%Y-%m-%d')
        }
        
        headers = {'X-API-Key': self.api_key}
        
        try:
            response = requests.get(f"{self.base_url}/measurements", 
                                   params=params, 
                                   headers=headers)
            response.raise_for_status()
            data = response.json()
            
            if 'results' not in data or len(data['results']) == 0:
                print("No measurement results found.")
                print("Using sample data instead...")
                return self._generate_sample_measurements(city=city, parameter=parameter)
            
            measurements = []
            for m in data['results']:
                coords = m.get('coordinates', {})
                measurements.append({
                    'location_id': m.get('locationId'),
                    'location': m.get('location'),
                    'city': m.get('city'),
                    'parameter': parameter,
                    'value': m.get('value'),
                    'unit': m.get('unit', 'µg/m³'),
                    'date': m.get('date', {}).get('utc'),
                    'latitude': coords.get('latitude'),
                    'longitude': coords.get('longitude')
                })
            
            self.data = pd.DataFrame(measurements)
            self.data['date'] = pd.to_datetime(self.data['date'])
            self.data = self.data.dropna(subset=['latitude', 'longitude', 'value'])
            
            print(f"✓ Fetched {len(self.data)} measurements")
            print(f"  Date range: {self.data['date'].min()} to {self.data['date'].max()}")
            print(f"  Unique sensors: {self.data['location'].nunique()}")
            print(f"  Value range: {self.data['value'].min():.2f} - {self.data['value'].max():.2f} {self.data['unit'].iloc[0]}")
            
            # Save to file
            save_path = os.path.join(AQ_DIR, f'measurements_{city}_{parameter}.csv')
            self.data.to_csv(save_path, index=False)
            print(f"✓ Saved to: {save_path}")
            
            return self.data
            
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                print(f"❌ Authentication failed. Invalid API key.")
            else:
                print(f"❌ HTTP Error: {e}")
            print("Using sample data instead...")
            return self._generate_sample_measurements(city=city, parameter=parameter)
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching measurements: {e}")
            print("Using sample data instead...")
            return self._generate_sample_measurements(city=city, parameter=parameter)
    
    def aggregate_by_location(self, method='mean'):
        """
        Aggregate measurements by sensor location.
        
        This creates one data point per sensor, which is useful for:
        1. Building spatial point cloud (lat, lon, avg_pollution)
        2. Analyzing sensor network topology
        
        Parameters:
        - method: Aggregation method ('mean', 'median', 'max', 'std')
        
        Returns:
        - DataFrame with one row per sensor location
        """
        if self.data is None:
            print("No measurement data available. Call fetch_measurements() first.")
            return None
        
        print(f"Aggregating measurements by location using '{method}'...")
        
        # Group by location and compute statistics
        agg_dict = {
            'value': [method, 'count', 'std', 'min', 'max'],
            'latitude': 'first',
            'longitude': 'first',
            'unit': 'first',
            'parameter': 'first'
        }
        
        aggregated = self.data.groupby('location').agg(agg_dict).reset_index()
        
        # Flatten column names
        aggregated.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                             for col in aggregated.columns.values]
        
        # Rename for clarity
        aggregated.rename(columns={
            f'value_{method}': 'pollution_value',
            'value_count': 'num_measurements',
            'value_std': 'pollution_std',
            'value_min': 'pollution_min',
            'value_max': 'pollution_max',
            'latitude_first': 'latitude',
            'longitude_first': 'longitude',
            'unit_first': 'unit',
            'parameter_first': 'parameter'
        }, inplace=True)
        
        print(f"✓ Aggregated to {len(aggregated)} sensor locations")
        print(f"  Mean measurements per sensor: {aggregated['num_measurements'].mean():.1f}")
        
        return aggregated
    
    def create_spatial_point_cloud(self, include_pollution=True, normalize=True):
        """
        Create point cloud representation of sensor network.
        
        Mathematical formulation:
        - Without pollution: X = {(lat_i, lon_i) | i = 1,...,n} ⊂ R²
        - With pollution: X = {(lat_i, lon_i, p_i) | i = 1,...,n} ⊂ R³
        
        where p_i is the pollution value (or normalized pollution).
        
        Parameters:
        - include_pollution: If True, create 3D point cloud (lat, lon, pollution)
                            If False, create 2D point cloud (lat, lon)
        - normalize: If True, normalize coordinates to [0,1] range
        
        Returns:
        - numpy array of shape (n_sensors, 2) or (n_sensors, 3)
        """
        aggregated = self.aggregate_by_location()
        if aggregated is None:
            return None
        
        if include_pollution:
            points = aggregated[['latitude', 'longitude', 'pollution_value']].values
            print(f"Created 3D point cloud: {points.shape}")
        else:
            points = aggregated[['latitude', 'longitude']].values
            print(f"Created 2D point cloud: {points.shape}")
        
        if normalize:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            points = scaler.fit_transform(points)
            print("✓ Normalized coordinates to [0,1]")
        
        return points, aggregated
    
    def visualize_sensor_network(self, save_path=None):
        """
        Visualize the spatial distribution of sensors and pollution levels.
        """
        aggregated = self.aggregate_by_location()
        if aggregated is None:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Sensor locations
        ax1 = axes[0]
        scatter1 = ax1.scatter(aggregated['longitude'], 
                              aggregated['latitude'],
                              c=aggregated['pollution_value'],
                              s=100, 
                              cmap='YlOrRd',
                              edgecolors='black',
                              alpha=0.7)
        ax1.set_xlabel('Longitude')
        ax1.set_ylabel('Latitude')
        ax1.set_title(f'Air Quality Sensor Network\n({len(aggregated)} sensors)')
        ax1.grid(True, alpha=0.3)
        plt.colorbar(scatter1, ax=ax1, label=f'{aggregated["parameter"].iloc[0].upper()} ({aggregated["unit"].iloc[0]})')
        
        # Plot 2: Pollution distribution
        ax2 = axes[1]
        ax2.hist(aggregated['pollution_value'], bins=20, edgecolor='black', alpha=0.7)
        ax2.set_xlabel(f'{aggregated["parameter"].iloc[0].upper()} Value ({aggregated["unit"].iloc[0]})')
        ax2.set_ylabel('Number of Sensors')
        ax2.set_title('Pollution Value Distribution')
        ax2.axvline(aggregated['pollution_value'].mean(), color='red', 
                   linestyle='--', linewidth=2, label=f'Mean: {aggregated["pollution_value"].mean():.1f}')
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved visualization to: {save_path}")
        
        plt.show()
        
        return fig


# Convenience function for quick start
def quick_load_delhi_pm25(api_key=None, use_sample=False):
    """
    Quick loader for Delhi PM2.5 data - useful for getting started quickly.
    
    Parameters:
    - api_key: OpenAQ API key (optional, will use sample data if not provided)
    - use_sample: If True, force use of sample data even if API key is available
    
    Returns:
    - IndianAirQualityData object with data loaded
    """
    if use_sample:
        aq = IndianAirQualityData(api_key=None)
    else:
        aq = IndianAirQualityData(api_key=api_key)
    
    aq.fetch_measurements(city='Delhi', parameter='pm25', limit=10000)
    return aq


if __name__ == '__main__':
    # Example usage
    print("=" * 70)
    print("INDIAN AIR QUALITY DATA ACQUISITION")
    print("=" * 70)
    print("\nNOTE: This will use sample data unless you provide an API key.")
    print("To use real OpenAQ data, pass api_key parameter:")
    print("  aq = IndianAirQualityData(api_key='your-key-here')")
    print("=" * 70)
    
    # Use sample data for demonstration
    aq = IndianAirQualityData()  # No API key = sample data
    
    # Fetch sensor locations
    locations = aq.fetch_locations(country='IN', city='Delhi', limit=100)
    
    if locations is not None:
        print("\nSample locations:")
        print(locations.head())
    
    # Fetch measurements
    measurements = aq.fetch_measurements(city='Delhi', parameter='pm25', limit=5000)
    
    if measurements is not None:
        print("\nSample measurements:")
        print(measurements.head())
        
        # Create point cloud
        point_cloud, aggregated = aq.create_spatial_point_cloud(include_pollution=True)
        print("\nPoint cloud shape:", point_cloud.shape)
        print("Point cloud (first 5 sensors):")
        print(point_cloud[:5])
        
        # Visualize
        fig_path = os.path.join(os.path.dirname(__file__), '../figures/sensor_network_spatial.png')
        aq.visualize_sensor_network(save_path=fig_path)
