"""data/all_prices.csv with all three markets in Rs per 10 kg -> data/all_prices_rs.csv. Run: python build_prices_inr.py
Chicago:  cents per pound / 100 x 22.0462 pounds in 10 kg x rupees per dollar.  Malaysia: ringgit per tonne / 100 x rupees per ringgit.
The exchange rate is that day's; on a currency holiday the last earlier one is used. Import duty, freight, refining and tax are NOT included."""
import pandas as pd
t=pd.read_csv('data/all_prices.csv',parse_dates=['date']).set_index('date'); fx=pd.read_csv('data/fx.csv',parse_dates=['date']).set_index('date')
q=lambda c:fx[c].dropna().reindex(t.index.union(fx.index)).ffill().reindex(t.index)
usd,myr=q('inr_per_usd'),q('myr_per_usd'); last=fx.myr_per_usd.dropna().index[-1]
r=pd.DataFrame({'day':t.day,'indore_rs_per_10kg':t.indore_rs_per_10kg,'chicago_rs_per_10kg':(t.chicago_cents_per_lb/100*22.0462*usd).round(1),'malaysia_rs_per_10kg':(t.malaysia_rm_per_tonne/100*usd/myr).round(1),'rs_per_dollar':usd.round(4),'rs_per_ringgit':(usd/myr).round(4)})
r['note']=[' | '.join(x for x in((a if isinstance(a,str) else ''),('ringgit rate not yet published: last one used' if d>last and m==m else '')) if x) for d,a,m in zip(t.index,t.note,t.malaysia_rm_per_tonne)]
r.to_csv('data/all_prices_rs.csv',float_format='%.10g')
if __name__=='__main__':
    c=['indore_rs_per_10kg','chicago_rs_per_10kg','malaysia_rs_per_10kg']; assert (r[c].notna().values==t.iloc[:,1:4].notna().values).all()
    print(len(r),'rows'); print(r[c].groupby(r.index.year).mean().round(0)); print(r.tail(9).to_string()); print(r.loc['2024-01-02':'2024-01-04'].to_string())
