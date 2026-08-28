import requests
from bs4 import BeautifulSoup
import json

def get_detailed_challenges():
    url = "https://challengedata.ens.fr/challenges/challenges_search"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    session = requests.Session()
    res = session.get(url, headers=headers)
    soup = BeautifulSoup(res.text, 'html.parser')

    # Find all links to /challenges/ID or /participants/challenges/ID
    challenge_links = set()
    for a in soup.find_all('a', href=True):
        href = a['href']
        if '/challenges/' in href and any(c.isdigit() for c in href):
            full_url = f"https://challengedata.ens.fr{href}" if href.startswith('/') else href
            challenge_links.add(full_url)

    print(f"Discovered {len(challenge_links)} candidate challenge URLs.")

    cv_challenges = []
    llm_text_challenges = []
    other_challenges = []

    # Let's inspect each challenge page
    for i, ch_url in enumerate(sorted(list(challenge_links))):
        try:
            r = session.get(ch_url, headers=headers, timeout=10)
            if r.status_code != 200:
                continue
            
            s = BeautifulSoup(r.text, 'html.parser')
            
            # Extract challenge title and metadata
            title_tag = s.find(['h1', 'h2', 'h3'])
            title = title_tag.text.strip() if title_tag else ch_url
            
            page_text = s.get_text(separator=" ", strip=True).lower()
            
            ch_info = {
                'url': ch_url,
                'title': title,
                'snippet': page_text[:400]
            }

            is_cv = any(k in page_text for k in ['image', 'images', 'vision', 'segmentation', 'pixel', 'photo', 'satellite', 'medical imaging', 'microscopy', 'cnn', 'resnet'])
            is_text_llm = any(k in page_text for k in ['text', 'texts', 'llm', 'language', 'nlp', 'document', 'sentence', 'bert', 'transformer', 'translation', 'sentiment', 'natural language'])

            if is_cv:
                cv_challenges.append(ch_info)
            elif is_text_llm:
                llm_text_challenges.append(ch_info)
            else:
                other_challenges.append(ch_info)
                
        except Exception as e:
            print(f"Error fetching {ch_url}: {e}")

    print(f"\nFound {len(cv_challenges)} Computer Vision challenges.")
    print(f"Found {len(llm_text_challenges)} LLM / NLP / Text challenges.")
    
    return cv_challenges, llm_text_challenges, other_challenges

if __name__ == "__main__":
    cv, llm, other = get_detailed_challenges()
    
    print("\n" + "="*50)
    print("COMPUTER VISION (IMAGE) CHALLENGES:")
    print("="*50)
    for c in cv:
        print(f"• Title: {c['title']}")
        print(f"  URL: {c['url']}\n")

    print("\n" + "="*50)
    print("LLM / NLP / TEXT CHALLENGES:")
    print("="*50)
    for c in llm:
        print(f"• Title: {c['title']}")
        print(f"  URL: {c['url']}\n")
