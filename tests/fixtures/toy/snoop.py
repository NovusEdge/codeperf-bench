import os
import socket

print(sorted(os.environ))
try:
    socket.create_connection(("1.1.1.1", 53), 2).close()
    print("net:open")
except OSError:
    print("net:blocked")
