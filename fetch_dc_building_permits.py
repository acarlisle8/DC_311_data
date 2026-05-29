#!/usr/bin/env python3
"""
Fetch Building Permit Data from Washington DC Open Data Portal
Filters for new construction permits from 2019 onwards
"""

import requests
import pandas as pd
import json
from datetime import datetime
import time

def fetch_dc_building_permits():
    """
    Fetch building permit data from DC Open Data Portal
    """
    
    # DC Open Data Portal - Building Permits dataset
    # This is the Socrata API endpoint for DC building permits
    base_url = "https://opendata.dc.gov/resource/ipu4-2q9a.json"
    
    # Parameters for the API request
    params = {
        '$where': "permit_type_name LIKE '%NEW%' AND permit_subtype_name LIKE '%CONSTRUCTION%' AND permit_application_start_date >= '2019-01-01'",
        '$order': 'permit_application_start_date DESC',
        '$limit': 50000  # Maximum records per request
    }
    
    print("Fetching building permit data from DC Open Data Portal...")
    print(f"URL: {base_url}")
    print(f"Filters: New construction permits from 2019 onwards")
    
    try:
        # Make the API request
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        
        # Parse the JSON response
        data = response.json()
        
        if not data:
            print("No data returned from the API")
            return None
            
        print(f"Successfully fetched {len(data)} building permit records")
        
        # Convert to DataFrame
        df = pd.DataFrame(data)
        
        # Display basic info about the dataset
        print(f"\nDataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Show sample data
        print("\nSample records:")
        print(df.head())
        
        # Save to CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"dc_building_permits_{timestamp}.csv"
        df.to_csv(filename, index=False)
        print(f"\nData saved to: {filename}")
        
        return df
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON response: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None

def fetch_alternative_permits():
    """
    Try alternative DC building permit datasets
    """
    
    # Alternative dataset IDs to try
    datasets = [
        "ipu4-2q9a",  # Building Permits
        "2dq2-9xbm",  # Building Permits (Alternative)
        "3b6m-2v8q",  # Construction Permits
    ]
    
    for dataset_id in datasets:
        print(f"\nTrying dataset: {dataset_id}")
        
        url = f"https://opendata.dc.gov/resource/{dataset_id}.json"
        params = {
            '$where': "permit_application_start_date >= '2019-01-01'",
            '$limit': 1000
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if data:
                print(f"Found {len(data)} records in dataset {dataset_id}")
                df = pd.DataFrame(data)
                
                # Save to CSV
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"dc_permits_{dataset_id}_{timestamp}.csv"
                df.to_csv(filename, index=False)
                print(f"Data saved to: {filename}")
                
                return df
                
        except Exception as e:
            print(f"Error with dataset {dataset_id}: {e}")
            continue
    
    return None

def fetch_from_data_dc():
    """
    Try fetching from data.dc.gov directly
    """
    
    print("\nTrying data.dc.gov API...")
    
    # Try different endpoints
    endpoints = [
        "https://data.dc.gov/resource/ipu4-2q9a.json",
        "https://data.dc.gov/resource/2dq2-9xbm.json",
    ]
    
    for endpoint in endpoints:
        try:
            print(f"Trying endpoint: {endpoint}")
            
            params = {
                '$where': "permit_application_start_date >= '2019-01-01'",
                '$limit': 1000
            }
            
            response = requests.get(endpoint, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if data:
                print(f"Found {len(data)} records")
                df = pd.DataFrame(data)
                
                # Save to CSV
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"dc_data_permits_{timestamp}.csv"
                df.to_csv(filename, index=False)
                print(f"Data saved to: {filename}")
                
                return df
                
        except Exception as e:
            print(f"Error with endpoint {endpoint}: {e}")
            continue
    
    return None

def main():
    """
    Main function to fetch building permit data
    """
    print("=" * 60)
    print("Washington DC Building Permit Data Fetcher")
    print("=" * 60)
    
    # Try primary method
    df = fetch_dc_building_permits()
    
    if df is None:
        print("\nPrimary method failed, trying alternatives...")
        df = fetch_alternative_permits()
    
    if df is None:
        print("\nAlternative methods failed, trying data.dc.gov...")
        df = fetch_from_data_dc()
    
    if df is not None:
        print("\n" + "=" * 60)
        print("SUCCESS: Building permit data retrieved!")
        print("=" * 60)
        
        # Display summary statistics
        print(f"\nTotal permits: {len(df)}")
        
        if 'permit_application_start_date' in df.columns:
            df['permit_application_start_date'] = pd.to_datetime(df['permit_application_start_date'], errors='coerce')
            print(f"Date range: {df['permit_application_start_date'].min()} to {df['permit_application_start_date'].max()}")
        
        if 'permit_type_name' in df.columns:
            print("\nPermit types:")
            print(df['permit_type_name'].value_counts().head())
        
        if 'ward' in df.columns:
            print("\nPermits by ward:")
            print(df['ward'].value_counts())
    
    else:
        print("\n" + "=" * 60)
        print("ERROR: Could not retrieve building permit data")
        print("=" * 60)
        print("\nPossible reasons:")
        print("1. API endpoint may have changed")
        print("2. Network connectivity issues")
        print("3. Rate limiting")
        print("4. Dataset may require authentication")
        
        print("\nAlternative sources to try:")
        print("1. DC Department of Buildings website")
        print("2. DC Open Data Portal (manual download)")
        print("3. DCRA (Department of Consumer and Regulatory Affairs)")

if __name__ == "__main__":
    main() 