PRAGMA foreign_keys = ON;

CREATE TABLE sessions (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    observed_at TEXT NOT NULL,
    UNIQUE(user_id, ordinal),
    UNIQUE(user_id, id)
);

CREATE TABLE messages (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    session_id INTEGER NOT NULL,
    turn_index INTEGER NOT NULL CHECK(turn_index >= 0),
    role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
    content TEXT NOT NULL,
    UNIQUE(session_id,turn_index),
    UNIQUE(user_id,id),
    FOREIGN KEY(user_id,session_id) REFERENCES sessions(user_id,id) ON DELETE CASCADE
);

CREATE TABLE episodes (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    message_id INTEGER NOT NULL,
    subject TEXT NOT NULL,
    attribute TEXT NOT NULL,
    body TEXT NOT NULL,
    UNIQUE(user_id,id),
    UNIQUE(message_id,subject,attribute,body),
    FOREIGN KEY(user_id,message_id) REFERENCES messages(user_id,id) ON DELETE CASCADE
);
