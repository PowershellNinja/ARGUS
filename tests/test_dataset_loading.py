from app.config import load_datasets


def test_load_datasets():
    datasets = load_datasets('app/datasets')
    assert 'invoices' in datasets
    ds = datasets['invoices']
    assert 'sender_company_name' in ds.output_schema['properties']
    assert 'Rules:' in ds.system_prompt
