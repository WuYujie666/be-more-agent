PRAGMA foreign_keys=ON;
CREATE TABLE sessions(
 user_id TEXT NOT NULL, ordinal INTEGER NOT NULL, observed_at TEXT NOT NULL,
 PRIMARY KEY(user_id,ordinal));
CREATE TABLE messages(
 user_id TEXT NOT NULL, ordinal INTEGER NOT NULL, turn INTEGER NOT NULL,
 role TEXT NOT NULL, content TEXT NOT NULL,
 PRIMARY KEY(user_id,ordinal,turn),
 FOREIGN KEY(user_id,ordinal) REFERENCES sessions ON DELETE CASCADE);
CREATE TABLE episodes(
 user_id TEXT NOT NULL, memory_id TEXT NOT NULL, subject TEXT NOT NULL,
 attribute TEXT NOT NULL, PRIMARY KEY(user_id,memory_id));
CREATE TABLE sources(
 user_id TEXT NOT NULL, memory_id TEXT NOT NULL, ordinal INTEGER NOT NULL, turn INTEGER NOT NULL,
 PRIMARY KEY(user_id,memory_id,ordinal,turn),
 FOREIGN KEY(user_id,memory_id) REFERENCES episodes ON DELETE CASCADE,
 FOREIGN KEY(user_id,ordinal,turn) REFERENCES messages ON DELETE CASCADE);
CREATE INDEX by_message ON sources(user_id,ordinal,turn);
CREATE TABLE facts(
 id INTEGER PRIMARY KEY,user_id TEXT NOT NULL,subject TEXT NOT NULL,
 predicate TEXT NOT NULL,value TEXT NOT NULL,content TEXT NOT NULL,valid_from TEXT NOT NULL, is_single INTEGER NOT NULL CHECK(is_single IN (0,1)),
 valid_to TEXT CHECK(valid_to IS NULL OR valid_to>=valid_from),UNIQUE(user_id,id));
CREATE UNIQUE INDEX one_current ON facts(user_id,subject,predicate)
 WHERE valid_to IS NULL AND is_single=1;
CREATE UNIQUE INDEX active_values ON facts(user_id,subject,predicate,value)
 WHERE valid_to IS NULL;
CREATE VIEW current_facts AS SELECT * FROM facts WHERE valid_to IS NULL;
CREATE TABLE fact_evidence(
 user_id TEXT NOT NULL,fact_id INTEGER NOT NULL,memory_id TEXT NOT NULL,
 PRIMARY KEY(fact_id,memory_id),
 FOREIGN KEY(user_id,fact_id) REFERENCES facts(user_id,id) ON DELETE CASCADE,
 FOREIGN KEY(user_id,memory_id) REFERENCES episodes ON DELETE CASCADE);
CREATE INDEX by_memory ON fact_evidence(user_id,memory_id);
CREATE TRIGGER prune AFTER DELETE ON fact_evidence
WHEN NOT EXISTS(SELECT 1 FROM fact_evidence WHERE fact_id=old.fact_id)
BEGIN DELETE FROM facts WHERE id=old.fact_id; END;
