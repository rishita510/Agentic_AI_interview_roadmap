
import time
import random
from functools import wraps

def retry(max_retries, delay=1, max_delay=30):

    def decorator(func):

        @wraps(func)
        def wrapper(*args, **kwargs):

            for attempt in range(max_retries):

                try:
                    return func(*args, **kwargs)

                except Exception:

                    if attempt == max_retries - 1:
                        raise

                    wait_time = min(
                        max_delay,
                        delay * (2 ** attempt)
                    )

                    jitter = random.uniform(0, wait_time)

                    print(f"Retrying in {jitter:.2f} seconds")

                    time.sleep(jitter)

        return wrapper

    return decorator
