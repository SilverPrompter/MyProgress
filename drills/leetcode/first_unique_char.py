# LeetCode 387: position of the first character that appears only once, or -1.
# Pattern: hash-map counting. Pass 1 tallies every letter, pass 2 walks the
# positions and stops at the first letter whose tally is 1.

def first_uniques(s):
    count = {}
    for x in s:
        if x not in count:
            count[x] = 1
        else:
            count[x] += 1
    for i in range(len(s)):
        if count[s[i]] == 1:
            return i
    return -1


if __name__ == "__main__":
    assert first_uniques("loop") == 0
    assert first_uniques("eel") == 2
    assert first_uniques("aabcb") == 3
    assert first_uniques("noon") == -1
    assert first_uniques("") == -1      # edge case: empty string
    print("all tests pass")
