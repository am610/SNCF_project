import requests
from bs4 import BeautifulSoup

def main():
    with open("challenge_166_page.html", "r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html.parser")
    
    # Extract text contents from main containers
    print("=== CHALLENGE 166 TEXT CONTENT ===")
    containers = soup.find_all(['div', 'section', 'article'])
    for c in containers:
        # look for elements with text about problem, metric, dataset
        text = c.get_text(separator="\n", strip=True)
        if "Metric" in text or "metric" in text or "SNCF" in text or "target" in text or "validation" in text:
            print("--- CONTAINER ---")
            print(text[:1500])
            print("...\n")

if __name__ == "__main__":
    main()
