CC      = cc
CFLAGS  = -std=c11 -Wall -Wextra -Wpedantic -O2
LDLIBS  = -lm

TARGET  = template-matching
SRC     = template-matching.c

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
