WITH base_logs AS (
    SELECT
        requester
        , destination_name
        , status_code
        , latency_ms
        , time_to_first_byte_ms
        , logging_error_codes
        , prompt_tokens
        , completion_tokens
        , total_tokens
    FROM gateway_inference_logs
)
SELECT
    requester
    , destination_name
    , COUNT(*) AS total_requests
    , SUM(
        CASE
            WHEN status_code BETWEEN 200 AND 299
                AND NOT ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')
            THEN 1
            ELSE 0
        END
    ) AS successful_requests
    , PERCENTILE_CONT(0.50) WITHIN GROUP (
        ORDER BY CASE
            WHEN status_code BETWEEN 200 AND 299
                AND NOT ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')
            THEN CAST(latency_ms AS DOUBLE)
        END
    ) AS p50_latency_ms
    , PERCENTILE_CONT(0.95) WITHIN GROUP (
        ORDER BY CASE
            WHEN status_code BETWEEN 200 AND 299
                AND NOT ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')
            THEN CAST(latency_ms AS DOUBLE)
        END
    ) AS p95_latency_ms
    , PERCENTILE_CONT(0.50) WITHIN GROUP (
        ORDER BY CASE
            WHEN status_code BETWEEN 200 AND 299
                AND NOT ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')
            THEN CAST(time_to_first_byte_ms AS DOUBLE)
        END
    ) AS p50_ttfb_ms
    , PERCENTILE_CONT(0.95) WITHIN GROUP (
        ORDER BY CASE
            WHEN status_code BETWEEN 200 AND 299
                AND NOT ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')
            THEN CAST(time_to_first_byte_ms AS DOUBLE)
        END
    ) AS p95_ttfb_ms
    , CAST(
        SUM(
            CASE
                WHEN status_code >= 400
                    OR ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')
                THEN 1
                ELSE 0
            END
        ) AS DOUBLE
    ) / CAST(NULLIF(COUNT(*), 0) AS DOUBLE) AS error_rate
    , CAST(SUM(CASE WHEN status_code = 429 THEN 1 ELSE 0 END) AS DOUBLE)
        / CAST(NULLIF(COUNT(*), 0) AS DOUBLE) AS rate_429
    , SUM(
        CASE
            WHEN status_code = 403
                AND ARRAY_CONTAINS(logging_error_codes, 'GUARDRAIL_BLOCKED')
            THEN 1
            ELSE 0
        END
    ) AS guardrail_blocked_count
    , SUM(prompt_tokens) AS total_prompt_tokens
    , SUM(completion_tokens) AS total_completion_tokens
    , SUM(total_tokens) AS total_tokens
FROM base_logs
GROUP BY
    requester
    , destination_name
ORDER BY
    requester ASC
    , destination_name ASC
