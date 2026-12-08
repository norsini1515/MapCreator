# log/decorators (planned)

Decorators that log something about a function call. None are built yet.

| Category | When it acts | Example |
|----------|--------------|---------|
| observer | after the call | counts or shape of the output |
| around   | both sides     | timing, entry and exit markers |

## What to know before jumping in

- Each category gets its own module here.
- A decorator receives its logger when the function is decorated and only
  logs; it never sets up output, so it stays silent until a program calls
  `log.configure`.
