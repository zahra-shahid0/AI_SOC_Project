import requests


API_URL = "http://127.0.0.1:5000/predict"


def main():
    sample_payload = {
        "duration": 0,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
        "src_bytes": 181,
        "dst_bytes": 5450,
        "land": 0,
        "wrong_fragment": 0,
        "urgent": 0,
        "hot": 0,
        "num_failed_logins": 0,
        "logged_in": 1,
        "num_compromised": 0,
        "root_shell": 0,
        "su_attempted": 0,
        "num_root": 0,
        "num_file_creations": 0,
        "num_shells": 0,
        "num_access_files": 0,
        "num_outbound_cmds": 0,
        "is_host_login": 0,
        "is_guest_login": 0,
        "count": 9,
        "srv_count": 9,
        "serror_rate": 0.0,
        "srv_serror_rate": 0.0,
        "rerror_rate": 0.0,
        "srv_rerror_rate": 0.0,
        "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0,
        "srv_diff_host_rate": 0.0,
        "dst_host_count": 9,
        "dst_host_srv_count": 9,
        "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0,
        "dst_host_same_src_port_rate": 0.11,
        "dst_host_srv_diff_host_rate": 0.0,
        "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0,
        "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    }

    try:
        response = requests.post(API_URL, json=sample_payload, timeout=10)
        response.raise_for_status()
        print("API request successful.")
        print("Response JSON:")
        print(response.json())
    except requests.exceptions.ConnectionError:
        print("Connection error: Could not connect to API.")
        print("Make sure Flask app is running at http://127.0.0.1:5000")
    except requests.exceptions.HTTPError as http_error:
        print(f"HTTP error: {http_error}")
        try:
            print("Error response:")
            print(response.json())
        except Exception:
            print(response.text)
    except requests.exceptions.RequestException as request_error:
        print(f"Request failed: {request_error}")


if __name__ == "__main__":
    main()
