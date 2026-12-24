"""Wait for the disposable Oracle container and print ORACLE_ADMIN_DSN for the reproduction."""

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import oracledb

STATE = Path(os.environ["STATE"])
READY_SECONDS = 900


def free():
    params = {"user": "system", "password": "oracle", "dsn": "localhost:1521/FREEPDB1"}
    return params, "oracle://system:oracle@localhost:1521/FREEPDB1"


def adb():
    """Mutual TLS needs a wallet. The official adapter only takes a descriptor, so the wallet
    directory goes inside it and the key is stored decrypted (the container is disposable)."""
    wallet = STATE / "tls_wallet"
    shutil.rmtree(wallet, ignore_errors=True)
    subprocess.run(
        ["docker", "cp", "adb-free:/u01/app/oracle/wallets/tls_wallet", str(wallet)], check=True, capture_output=True
    )
    pem = wallet / "ewallet.pem"
    password = (STATE / "WALLET").read_text().strip()
    key = subprocess.run(
        ["openssl", "pkey", "-in", str(pem), "-passin", f"pass:{password}"], check=True, capture_output=True, text=True
    ).stdout
    certificates = re.findall(r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", pem.read_text(), re.S)
    pem.write_text(key + "\n".join(certificates) + "\n")
    names = (wallet / "tnsnames.ora").read_text()
    descriptor = re.search(r"^myatp_tp\s*=\s*(.+?)(?=^\S+\s*=|\Z)", names, re.S | re.M | re.I).group(1)
    descriptor = re.sub(r"\s+", "", descriptor)
    descriptor = re.sub(r"\(security=", f"(security=(my_wallet_directory={wallet})", descriptor, flags=re.I)
    admin = (STATE / "ADMIN").read_text().strip()
    return {"user": "ADMIN", "password": admin, "dsn": descriptor}, f"oracle://ADMIN:{admin}@/?dsn={quote(descriptor)}"


def main():
    target = {"free": free, "adb": adb}[sys.argv[1]]
    start = time.monotonic()
    while True:
        try:
            params, url = target()
            with oracledb.connect(**params) as conn:
                print(f"ready after {time.monotonic() - start:.0f}s, version {conn.version}", flush=True)
            break
        except (subprocess.CalledProcessError, oracledb.Error, OSError, AttributeError) as exc:
            if time.monotonic() - start > READY_SECONDS:
                raise
            print(f"waiting: {type(exc).__name__}", flush=True)
            time.sleep(10)
    with open(os.environ["GITHUB_ENV"], "a") as env:
        env.write(f"ORACLE_ADMIN_DSN={url}\n")


if __name__ == "__main__":
    main()
