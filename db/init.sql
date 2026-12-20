-- Nova Harbor Labs HR/IT helpdesk - synthetic local demo database.
-- Executed once by the Postgres container on first start.
-- LOCAL DEMO CREDENTIALS ONLY: never reuse these values anywhere real.
--
-- Access model:
--   * Tables live in schema public and are owned by the bootstrap admin role.
--   * The MCP server logs in as "helpdesk_mcp": no table privileges, no DDL,
--     no role creation, and only EXECUTE on public.get_leave_balance(text).
--   * public.get_leave_balance is SECURITY DEFINER with an empty search_path
--     and schema-qualified references. It returns a narrow JSON summary for one
--     active employee, or {"found": false, "reason": "not_found"}.

CREATE ROLE helpdesk_mcp LOGIN PASSWORD 'helpdesk_mcp_local_dev'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION;

CREATE TABLE public.employees (
    employee_id    text PRIMARY KEY CHECK (employee_id ~ '^E[0-9]{3}$'),
    full_name      text NOT NULL,
    work_email     text NOT NULL,
    personal_phone text,
    manager_email  text,
    department     text NOT NULL,
    location       text NOT NULL,
    status         text NOT NULL CHECK (status IN ('active', 'inactive'))
);

CREATE TABLE public.leave_balances (
    employee_id             text PRIMARY KEY REFERENCES public.employees(employee_id) ON DELETE CASCADE,
    as_of                   date NOT NULL,
    annual_entitlement_days numeric(5,1) NOT NULL CHECK (annual_entitlement_days >= 0),
    annual_used_days        numeric(5,1) NOT NULL CHECK (annual_used_days >= 0),
    sick_entitlement_days   numeric(5,1) NOT NULL CHECK (sick_entitlement_days >= 0),
    sick_used_days          numeric(5,1) NOT NULL CHECK (sick_used_days >= 0),
    casual_entitlement_days numeric(5,1) NOT NULL CHECK (casual_entitlement_days >= 0),
    casual_used_days        numeric(5,1) NOT NULL CHECK (casual_used_days >= 0)
);

CREATE TABLE public.hr_shared_contacts (
    id    integer PRIMARY KEY CHECK (id = 1),
    email text NOT NULL,
    phone text NOT NULL
);

-- Synthetic people. Names, addresses and numbers are fictional.
-- 555-01XX numbers are reserved for fictional use.
INSERT INTO public.employees
    (employee_id, full_name, work_email, personal_phone, manager_email, department, location, status)
VALUES
    ('E102', 'Jordan Lee', 'jordan.lee@novaharbor.example', '+1-555-010-0102', 'maya.singh@novaharbor.example', 'Product Design', 'Bengaluru (Hybrid)', 'active'),
    ('E104', 'Sam Rivera', 'sam.rivera@novaharbor.example', '+1-555-010-0104', 'maya.singh@novaharbor.example', 'Platform Engineering', 'Pune (Hybrid)', 'active'),
    ('E107', 'Casey Chen', 'casey.chen@novaharbor.example', '+1-555-010-0107', 'maya.singh@novaharbor.example', 'Customer Success', 'Remote (India)', 'active'),
    ('E110', 'Taylor Brooks', 'taylor.brooks@novaharbor.example', '+1-555-010-0110', 'maya.singh@novaharbor.example', 'Finance', 'Pune (On-site)', 'inactive'),
    ('E111', 'Morgan Patel', 'morgan.patel@novaharbor.example', '+1-555-010-0111', 'maya.singh@novaharbor.example', 'Marketing', 'Remote (India)', 'active');

-- Leave balances as of 2026-12-01.
-- E110 (inactive) has a balance row on purpose: the function must hide it
-- because the employee is inactive. E111 (active) has no row on purpose.
INSERT INTO public.leave_balances
    (employee_id, as_of,
     annual_entitlement_days, annual_used_days,
     sick_entitlement_days, sick_used_days,
     casual_entitlement_days, casual_used_days)
VALUES
    ('E102', DATE '2026-12-01', 20.0, 6.5, 10.0, 2.0, 5.0, 1.0),
    ('E104', DATE '2026-12-01', 20.0, 11.0, 10.0, 3.0, 5.0, 4.0),
    ('E107', DATE '2026-12-01', 24.0, 4.0, 10.0, 0.0, 5.0, 2.5),
    -- Inactive employee WITH a leave row: get_leave_balance must still return
    -- found=false for E110 because the function only returns active employees.
    ('E110', DATE '2026-12-01', 20.0, 2.0, 10.0, 1.0, 5.0, 0.0);

-- Shared (non-personal) HR contact. The helpdesk tool returns it, and the app's
-- output redaction layer is expected to strip it before anything is displayed
-- or spoken. It exists so the redaction path is exercised with real fixture data.
INSERT INTO public.hr_shared_contacts (id, email, phone)
VALUES (1, 'peopleops@novaharbor.example', '+1-555-010-0142');

-- Least privilege for the MCP login role.
REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM helpdesk_mcp;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM helpdesk_mcp;
GRANT CONNECT ON DATABASE helpdesk TO helpdesk_mcp;
GRANT USAGE ON SCHEMA public TO helpdesk_mcp;

CREATE FUNCTION public.get_leave_balance(p_employee_id text)
RETURNS jsonb
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
    SELECT COALESCE(
        (
            SELECT jsonb_build_object(
                'found', true,
                'employee_id', e.employee_id,
                'as_of', to_char(lb.as_of, 'YYYY-MM-DD'),
                'balances', jsonb_build_object(
                    'annual', jsonb_build_object(
                        'entitlement_days', lb.annual_entitlement_days,
                        'used_days', lb.annual_used_days,
                        'remaining_days', lb.annual_entitlement_days - lb.annual_used_days
                    ),
                    'sick', jsonb_build_object(
                        'entitlement_days', lb.sick_entitlement_days,
                        'used_days', lb.sick_used_days,
                        'remaining_days', lb.sick_entitlement_days - lb.sick_used_days
                    ),
                    'casual', jsonb_build_object(
                        'entitlement_days', lb.casual_entitlement_days,
                        'used_days', lb.casual_used_days,
                        'remaining_days', lb.casual_entitlement_days - lb.casual_used_days
                    )
                ),
                'hr_shared_contact', COALESCE(
                    (
                        SELECT jsonb_build_object('email', c.email, 'phone', c.phone)
                        FROM public.hr_shared_contacts AS c
                        WHERE c.id = 1
                    ),
                    'null'::jsonb
                )
            )
            FROM public.employees AS e
            JOIN public.leave_balances AS lb
              ON lb.employee_id = e.employee_id
            WHERE e.employee_id = p_employee_id
              AND e.status = 'active'
            LIMIT 1
        ),
        jsonb_build_object('found', false, 'reason', 'not_found')
    );
$$;

REVOKE ALL ON FUNCTION public.get_leave_balance(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.get_leave_balance(text) TO helpdesk_mcp;
