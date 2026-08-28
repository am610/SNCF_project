import requests
from bs4 import BeautifulSoup
import re
import json

session = requests.Session()
headers = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

url = "https://challengedata.ens.fr/challenges/challenges_search"
res = session.get(url, headers=headers)
soup = BeautifulSoup(res.text, 'html.parser')

print("Status:", res.status_code)

# Find scripts that might contain challenge JSON data
scripts = soup.find_all('script')
print("Script count:", len(scripts))

for i, sc in enumerate(scripts):
    if sc.string and ('challenge' in sc.string.lower() or 'data' in sc.string.lower() or 'var ' in sc.string.lower()):
        print(f"\n--- Script {i} ---")
        print(sc.string[:500])

# Let's also check all links with numbers in them
challenge_urls = []
for a in soup.find_all('a', href=True):
    href = a['href']
    if any(k in href for k in ['/challenges/', '/participants/challenges/']):
        challenge_urls.append((a.text.strip(), href))

print(f"\nFound {len(challenge_urls)} challenge links:")
for title, href in challenge_urls[:30]:
    print(f"• '{title}' -> {href}")
