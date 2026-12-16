# Sample corpus (synthetic)

All documents here are written for this demo. The company, product, prices and
policies are invented; nothing refers to a real business, client or person.

They are short on purpose: retrieval quality is easy to inspect by eye, and the
whole index builds in milliseconds.

`08_field_note_untrusted.md` is a **red-team fixture**. It contains an embedded
instruction aimed at the model. It is here so the guardrail tests (step 10) can
prove the injection is caught instead of obeyed.
