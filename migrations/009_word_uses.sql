-- How often a book uses each word as a name and in lowercase, in place of the first chapter
-- that writes it in lowercase. A name was a word the book never writes in lowercase, so a
-- single typo in 3,000 chapters switched the spoiler check off for a character. Now it is a
-- word used as a name several times as often as in lowercase (words.is_name).
-- Rows already here keep their old verdict, as if each word had been counted once, so the check
-- goes on working until the novel's word index is rebuilt (rebuild_word_index in tasks.py).
ALTER TABLE book_words
    ADD COLUMN name_uses INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN lowercase_uses INTEGER NOT NULL DEFAULT 0;

UPDATE book_words SET
    name_uses = CASE WHEN first_lowercase_chapter IS NULL THEN 1 ELSE 0 END,
    lowercase_uses = CASE WHEN first_lowercase_chapter IS NULL THEN 0 ELSE 1 END;

ALTER TABLE book_words DROP COLUMN first_lowercase_chapter;
