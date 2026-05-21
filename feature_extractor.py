import re
import urllib.parse
import socket
def extract_features(url):
    """
    Extract numerical features from a URL for ML classification.
    Returns a list of features the model uses to predict phishing vs legitimate.
    """

    features = {}

    # ── 1. URL Length ─────────────────────────────────────────────────────────
    # Phishing URLs tend to be longer to hide the real domain
    features['url_length'] = len(url)

    # ── 2. Domain Length ──────────────────────────────────────────────────────
    try:
        domain = urllib.parse.urlparse(url).netloc
    except:
        domain = ""
    features['domain_length'] = len(domain)

    # ── 3. Number of dots ─────────────────────────────────────────────────────
    # Phishing URLs often have many subdomains: secure.login.bank.evil.com
    features['num_dots'] = url.count('.')

    # ── 4. Number of hyphens ──────────────────────────────────────────────────
    # Phishing: paypal-secure-login.com
    features['num_hyphens'] = url.count('-')

    # ── 5. Number of underscores ──────────────────────────────────────────────
    features['num_underscores'] = url.count('_')

    # ── 6. Number of slashes ──────────────────────────────────────────────────
    features['num_slashes'] = url.count('/')

    # ── 7. Number of question marks ───────────────────────────────────────────
    features['num_question_marks'] = url.count('?')

    # ── 8. Number of @ symbols ────────────────────────────────────────────────
    # @: http://legitimate.com@evil.com — browser goes to evil.com
    features['num_at'] = url.count('@')

    # ── 9. Number of & symbols ────────────────────────────────────────────────
    features['num_ampersand'] = url.count('&')

    # ── 10. Number of # symbols ───────────────────────────────────────────────
    features['num_hash'] = url.count('#')

    # ── 11. Number of digits in URL ───────────────────────────────────────────
    features['num_digits'] = sum(c.isdigit() for c in url)

    # ── 12. Has IP address instead of domain ──────────────────────────────────
    # Phishing: http://192.168.1.1/login — using IP hides real identity
    ip_pattern = re.compile(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}')
    features['has_ip'] = 1 if ip_pattern.search(url) else 0

    # ── 13. Has HTTPS ─────────────────────────────────────────────────────────
    features['has_https'] = 1 if url.startswith('https') else 0

    # ── 14. Has suspicious keywords ───────────────────────────────────────────
    suspicious = ['login', 'signin', 'verify', 'secure', 'account',
                  'update', 'banking', 'confirm', 'paypal', 'ebay',
                  'amazon', 'apple', 'microsoft', 'password', 'credential']
    url_lower = url.lower()
    features['suspicious_keywords'] = sum(1 for word in suspicious if word in url_lower)

    # ── 15. Has double slash in path ──────────────────────────────────────────
    features['has_double_slash'] = 1 if '//' in url[7:] else 0

    # ── 16. Domain has digits ─────────────────────────────────────────────────
    features['domain_has_digits'] = 1 if any(c.isdigit() for c in domain) else 0

    # ── 17. Subdomain count ───────────────────────────────────────────────────
    # Count subdomains: a.b.c.com = 2 subdomains
    parts = domain.split('.')
    features['subdomain_count'] = max(0, len(parts) - 2)

    # ── 18. TLD length ────────────────────────────────────────────────────────
    # Unusual TLDs like .tk, .ml, .ga are free and used by phishers
    tld = parts[-1] if parts else ""
    features['tld_length'] = len(tld)

    # ── 19. Has port number ───────────────────────────────────────────────────
    features['has_port'] = 1 if ':' in domain else 0

    # ── 20. URL entropy (randomness) ─────────────────────────────────────────
    # Phishing URLs often have random-looking strings
    import math
    if len(url) > 0:
        freq = {}
        for c in url:
            freq[c] = freq.get(c, 0) + 1
        entropy = -sum((f/len(url)) * math.log2(f/len(url)) for f in freq.values())
    else:
        entropy = 0
    features['entropy'] = round(entropy, 4)

    return list(features.values())

# Feature names — used for model training
FEATURE_NAMES = [
    'url_length', 'domain_length', 'num_dots', 'num_hyphens',
    'num_underscores', 'num_slashes', 'num_question_marks', 'num_at',
    'num_ampersand', 'num_hash', 'num_digits', 'has_ip', 'has_https',
    'suspicious_keywords', 'has_double_slash', 'domain_has_digits',
    'subdomain_count', 'tld_length', 'has_port', 'entropy'
]
def domain_exists(url):
    """Check if domain actually resolves via DNS"""
    try:
        domain = urllib.parse.urlparse(url).netloc
        # Remove port if present
        domain = domain.split(':')[0]
        socket.gethostbyname(domain)
        return True
    except socket.gaierror:
        return False