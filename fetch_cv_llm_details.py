import requests
from bs4 import BeautifulSoup

session = requests.Session()
headers = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

target_challenges = [
    (165, "Raidium Anatomic Structures Segmentation"),
    (157, "Valeo Industrial Computer Vision Quality Control"),
    (153, "SLB EchoCem Ultrasound Segmentation"),
    (164, "HrFlow.ai Behavioral Job Recommendation (NLP)"),
    (152, "ENS PSL ADMET Molecular Drug Discovery")
]

for ch_id, name in target_challenges:
    url = f"https://challengedata.ens.fr/challenges/{ch_id}"
    res = session.get(url, headers=headers)
    if res.status_code == 200:
        soup = BeautifulSoup(res.text, 'html.parser')
        text = soup.get_text(separator="\n", strip=True)
        lines = [l for l in text.split('\n') if len(l) > 10]
        
        print("\n" + "="*70)
        print(f"CHALLENGE {ch_id}: {name}")
        print(f"URL: {url}")
        print("="*70)
        for line in lines[10:25]:
            print(f"  • {line}")
