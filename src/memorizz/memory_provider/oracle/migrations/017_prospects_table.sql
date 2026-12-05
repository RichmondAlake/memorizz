-- First-class prospects table for the MemoRizz prospection loop.
-- Safe to run more than once.

DECLARE
    PROCEDURE ensure_object(ddl VARCHAR2) IS
    BEGIN
        EXECUTE IMMEDIATE ddl;
    EXCEPTION
        WHEN OTHERS THEN
            -- ORA-00955: already exists. ORA-01408: those columns are
            -- already indexed.
            IF SQLCODE NOT IN (-955, -1408) THEN
                RAISE;
            END IF;
    END;
BEGIN
    ensure_object('CREATE TABLE prospects (
        id RAW(16) DEFAULT SYS_GUID() PRIMARY KEY,
        prospect_id VARCHAR2(255) UNIQUE NOT NULL,
        record_type VARCHAR2(64) DEFAULT ''prospect'',
        agent_id VARCHAR2(255),
        memory_id VARCHAR2(255),
        thread_id VARCHAR2(255),
        user_id VARCHAR2(255),
        status VARCHAR2(32) DEFAULT ''proposed'',
        outcome VARCHAR2(64),
        decision VARCHAR2(64),
        predicted_situation CLOB,
        title VARCHAR2(512),
        message CLOB,
        seed CLOB CHECK (seed IS JSON),
        proposed_action CLOB CHECK (proposed_action IS JSON),
        source_memory_ids CLOB CHECK (source_memory_ids IS JSON),
        confidence NUMBER(5,4),
        score NUMBER(7,4),
        risk_tier NUMBER(2) DEFAULT 1,
        dedup_key VARCHAR2(255),
        proposal_id VARCHAR2(255),
        external NUMBER(1) DEFAULT 0,
        metadata CLOB CHECK (metadata IS JSON),
        created_at TIMESTAMP DEFAULT SYS_EXTRACT_UTC(SYSTIMESTAMP),
        updated_at TIMESTAMP DEFAULT SYS_EXTRACT_UTC(SYSTIMESTAMP),
        expires_at TIMESTAMP
    )');

    -- prospect_id is UNIQUE, which already indexes it.
    ensure_object('CREATE INDEX idx_prospects_agent_user_status ON prospects(agent_id, user_id, status)');
    ensure_object('CREATE INDEX idx_prospects_memory_id ON prospects(memory_id)');
    ensure_object('CREATE INDEX idx_prospects_dedup_key ON prospects(dedup_key)');
    ensure_object('CREATE INDEX idx_prospects_expires_at ON prospects(expires_at)');
END;
/

COMMIT;
