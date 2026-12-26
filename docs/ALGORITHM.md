# Algorithm

## 1. Extraction

```text
for sentence in split(turn):                 # at . ! ? and line breaks, at most 1000 characters
    for rule in RULES:                       # compiled once at import
        if sentence is a question and not rule.in_questions: skip
        for match in rule.pattern: rule.handler(match)
```

The handlers do what the pattern alone cannot:

* **Names** are read as a run of capitalised words, joined by "de", "of" and similar, and end at days and months. Lower-case names are accepted only after "trip to" and similar, or when the whole message is lower case.
* **Lists** are split at commas, "and" and "or". Clauses end at "but", "because", "so" and similar.
* **Negation** before a match blocks it ("not allergic to eggs", "don't want to visit Paris").
* **Ownership**: "my daughter Mia is allergic to nuts" is stored with `owner=Mia`.
* **Money** needs a currency symbol, except "spent 35 on taxi" and "budget is 500". Limits ("under $200"), wishes ("I'd like to book …") and unpaid amounts are not expenses. "$90 per night" is multiplied by a stated number of nights, and skipped with a warning if there is none.

The rules store what is stated, with one definitional exception: lactose intolerance also stores `dietary_avoid=dairy`, marked `derived_from`.

## 2. Updates

| Case | Effect |
|---|---|
| Same type and name | Merged, source turn added |
| Single-valued kind (`location`, `name`, `job_title`, `deadline` per subject, …) | Old value becomes `superseded` |
| Exclusive relation (`works_at`) | Old edge becomes `superseded` |
| Like after dislike, or the reverse | The older one becomes `superseded` |
| New budget | Old one becomes `superseded`; "increase by" changes the current total |
| Anything else | Accumulates |

The budget state is derived, not stored: `remaining = total - sum(active expenses)`.

## 3. Priorities

| Tier | Contents | Why this order |
|---|---|---|
| 0 Safety | allergies, intolerances, diet | Forgetting can cause harm |
| 1 Constraint | hard limits, budget | Forgetting makes answers wrong |
| 2 Commitment | profile, employer, goals, deadlines, events | Needed in most answers |
| 3 Context | strong preferences, dislikes, people, places, relations | Often useful |
| 4 Detail | mild preferences, items, rejected options | Sometimes useful |
| 5 Background | single expenses, activity count, the 5 newest history entries | Rarely needed |

Items are sorted by the key

```text
(group, -relevance, tier, -recency)
group = 0 for safety items, 1 if relevance > 0, else 2
```

The order is lexicographic. There are no weights, because there is no data to fit them to. Without a query, relevance is 0 and the key becomes tier, then recency.

**Relevance** is the summed inverse document frequency of the query terms found in the item, where $N$ is the number of items and $n_t$ the number containing term $t$:

$$\text{relevance}(q, d) = \sum_{t \in q \cap d} \ln\left(1 + \frac{N}{n_t}\right)$$

Words are stemmed lightly, and a short alias table connects questions with stored kinds ("restaurant" with `allergy`, "live" with `location`). An item without a direct match gets 0.5 if its node is adjacent to a node named in the query.

## 4. Token budget

```text
for item in sorted(items):
    if count(section with item) still fits: add item
while count(rendered text) > limit: drop the last added item
```

An item that does not fit is skipped and smaller ones may still follow. Items are never cut. The final loop is needed because BPE counts of parts do not add up exactly to the count of the whole. The limit holds for the counter in use, so use `tiktoken` if the real model limit is tight.

## 5. Token counting

The default counter applies fixed costs to runs of characters: one token per 10 letters, 5 capitals, 3 digits or 2 punctuation marks, rounded up, plus line breaks and indentation. The constants were chosen by comparison with `o200k_base` on the benchmark texts:

| Text | Original estimate / real | Current estimate / real |
|---|---:|---:|
| Transcripts | 0.99 | 1.06 |
| Compressed output of the original version | **0.69** | 0.99 |

The original counted `no_packed_schedule` as one token. It therefore undercounted only the compressed side, and overstated every ratio by about 1.4×.

## 6. LLM patches

A proposed fact is accepted when its value occurs in the user's message as consecutive words, or when every number and at least half of the words of four or more letters do. Both ends of a relation must be known or mentioned, and an invalidation must name something the user mentioned. This check is lexical: it stops invented content but not a wrong reading of words that are present.

## 7. Complexity

$n$ nodes, $k$ nodes of one type, $d$ degree of a node, $m$ items, $s$ items in a section.

| Operation | Expected time |
|---|---|
| Node by id, or by type and name | O(1) |
| Insert or update a node | O(1) |
| Add an edge | O(1); O(d) for an exclusive relation |
| Neighbours | O(d) |
| `query(type)` | O(k log k) |
| Set a single-valued fact, a dislike or a budget | O(k) |
| `find_named` (used by "forget X") | O(n) |
| `remove_node` | O(n) |
| Compress without a limit | O(m log m) |
| Compress with a limit | O(m log m) plus O(s) for each item that is tried |
