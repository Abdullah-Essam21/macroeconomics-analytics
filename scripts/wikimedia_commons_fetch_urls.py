import requests
import pandas as pd
import time

def get_first_commons_image(search_term):
    """Searches Commons for a string and returns the first image result URL."""
    # 1. Check if the name is valid (not None or NaN)
    if not isinstance(search_term, str) or not search_term.strip():
        return None

    base_url = "https://commons.wikimedia.org/w/api.php"
    
    # 2. Wikipedia REQUIRES a User-Agent header to prevent blocking
    headers = {
        'User-Agent': 'ArchigosResearcherBot/1.0 (ay_haga@betengan.com)' 
    }
    
    # 3. Update the search params to EXCLUDE audio and INCLUDE only images
    search_params = {
        "action": "query",
        "format": "json",
        "list": "search",
        # Adding (filetype:bitmap) ensures we only get images like jpg, png, etc.
        "srsearch": f"{search_term} (filetype:bitmap)", 
        "srnamespace": 6, # 6 is the File namespace
        "srlimit": 1
    }
    
    try:
        # Fetch search results
        res = requests.get(base_url, params=search_params, headers=headers)
        
        # Check if the response is actually valid before parsing JSON
        if res.status_code != 200:
            print(f"Server error {res.status_code} for {search_term}")
            return None
            
        response = res.json()
        search_results = response.get("query", {}).get("search", [])
        
        if not search_results:
            return None
        
        first_file_title = search_results[0]['title']
        
        # Fetch file info
        image_params = {
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "titles": first_file_title,
            "iiprop": "url"
        }
        
        img_res = requests.get(base_url, params=image_params, headers=headers)
        
        if img_res.status_code != 200:
            return None
            
        img_response = img_res.json()
        pages = img_response.get("query", {}).get("pages", {})
        
        for pg_id in pages:
            return pages[pg_id].get("imageinfo", [{}])[0].get("url")
            
    except Exception as e:
        print(f"Error searching for {search_term}: {e}")
    
    return None

# --- RUNNING THE PROCESS ---

# Load dataset
my_dataset = pd.read_csv("data/processed/macro_df_with_rulers.csv")

# Clean the leaders list: remove NaNs and convert everything to list
leaders = [name for name in my_dataset['leader'].unique() if pd.notna(name)]

results = []
for name in leaders:
    print(f"Finding image for: {name}...")
    url = get_first_commons_image(name)
    results.append({"Dataset_Name": name, "Image_URL": url})
    
    # Stay under the rate limit (5 requests per second is usually safe with a User-Agent)
    # time.sleep(0.3) 

# Output to new CSV
output_df = pd.DataFrame(results)
output_df.to_csv("data/processed/ruler_images_search.csv", index=False)
print("Finished! Check data/processed/ruler_images_search.csv")