-- A toolbox row says where its tool comes from: built_in (MemoRizz adds it
-- to every agent), custom (a function the author gave) or mcp (a connected
-- server lists it). Saving an agent mirrors all of its tools into this
-- table, so without the column an agent with five tools of its own showed
-- 28 rows with nothing to tell them apart.
--   SELECT name FROM toolbox WHERE origin = 'custom';
-- The provider adds the column at startup; this is the same change for a
-- schema managed by hand. Rows written before it stay NULL until their
-- agent is saved again. Safe to run more than once.

DECLARE
    present NUMBER;
BEGIN
    SELECT COUNT(*) INTO present
    FROM user_tab_columns
    WHERE table_name = 'TOOLBOX' AND column_name = 'ORIGIN';

    IF present = 0 THEN
        EXECUTE IMMEDIATE 'ALTER TABLE toolbox ADD (origin VARCHAR2(20))';
    END IF;
END;
/

COMMIT;
