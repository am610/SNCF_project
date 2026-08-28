import requests
from bs4 import BeautifulSoup
import pandas as pd

def fetch_challenges():
    url = "https://challengedata.ens.fr/challenges/challenges_search"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    res = requests.get(url, headers=headers)
    if res.status_code != 200:
        print(f"Failed to fetch {url}, status: {res.status_code}")
        return
        
    soup = BeautifulSoup(res.text, 'html.parser')
    
    challenges = []
    # Let's inspect challenge cards/rows
    for a in soup.find_all('a', href=True):
        href = a['href']
        if '/challenges/' in href and href.count('/') >= 2:
            title = a.text.strip()
            if title and title not in ['CHALLENGES', 'MY CHALLENGES', 'CURRENT SEASON', 'TEACHING CHALLENGES', 'ALL CHALLENGES']:
                challenges.append({'title': title, 'url': f"https://challengedata.ens.fr{href}" if href.startswith('/') else href})

    print(f"Found {len(challenges)} links. Inspecting unique challenge pages...")
    
    # Let's also fetch table or card containers directly
    cards = soup.find_all(['tr', 'div', 'article'], class_=lambda c: c and ('challenge' in c.lower() or 'item' in c.lower() or 'card' in c.lower()))
    print(f"Found {len(cards)} challenge containers.")
    
    # Dump full text or search for terms
    text = soup.get_text(separator="\n", strip=True)
    lines = [line for line in text.split('\n') if len(line) > 2]
    
    return lines, soup

if __name__ == "__main__":
    lines, soup = fetch_challenges()
    print("Page preview:")
    for line in lines[:50]:
        print(line)
