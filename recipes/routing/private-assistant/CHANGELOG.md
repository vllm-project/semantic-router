# Changelog

## 1.0.2 - 2027-01-01

- The feedback rules no longer read the previous instruction, so an earlier complaint can't count again.
- `escalate` also needs the recipe's feedback question to read the turn as negative, explicitly or implicitly.
- `another-approach` also matches a message that opens by asking for one, such as "Try another approach".

## 1.0.1 - 2026-12-28

- The example prompts are the recipe's own, a household's and an assistant's: photos to back up, a move abroad, a home's
  energy. They were Software Engineering's. Routing is unchanged.

## 1.0.0 - 2026-12-21

- First release of the Private Assistant routing recipe: everyday and private work on the free, fast and general
  levels, hard or failed work on the strong ones; its default recommendation style is Open Weights.
- In the preview it was called Hybrid AI (`hybrid-ai`), the name a recommendation style keeps; that id and its links
  still reach this recipe.
