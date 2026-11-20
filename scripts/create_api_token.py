"""Create an AgentShield API token (run by DevOps).

    python scripts/create_api_token.py alice

Prints:
  - the TOKEN: give it to the person (once; it can't be recovered)
  - the API_TOKEN_HASHES entry: add it to the backend's env (comma-separate several)

To revoke a token, delete its entry from API_TOKEN_HASHES and restart the API.
"""
import argparse
import hashlib
import re
import secrets


def main() -> None:
    p = argparse.ArgumentParser(description="Create an AgentShield API token.")
    p.add_argument("name", help="who/what the token is for, e.g. alice or ci (letters, digits, - _ .)")
    name = p.parse_args().name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        p.error("name may only contain letters, digits, '-', '_' and '.'")

    token = "ash_" + secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()

    print(f"Token for {name} (give this to them, it is shown only once):\n\n  {token}\n")
    print(f"Add this entry to API_TOKEN_HASHES on the backend:\n\n  {name}:{digest}\n")


if __name__ == "__main__":
    main()
