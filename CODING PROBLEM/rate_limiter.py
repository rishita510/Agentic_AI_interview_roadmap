
import time
from collections import deque

class RateLimiter:

    def __init__(self, limit, window):
        self.limit = limit
        self.window = window
        self.requests = deque()

    def allow_request(self):

        current_time = time.time()

        # Remove expired timestamps
        while self.requests and current_time - self.requests[0] >= self.window:
            self.requests.popleft()

        if len(self.requests) < self.limit:
            self.requests.append(current_time)
            return True

        return False
