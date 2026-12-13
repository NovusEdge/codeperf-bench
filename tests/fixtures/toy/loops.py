def fact(n):
    if n <= 1:
        return 1
    return n * fact(n - 1)


total = 0
for k in range(int(input())):
    total += fact(k)
print(total)
