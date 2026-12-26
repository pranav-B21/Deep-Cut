import re,json,subprocess,collections,numpy as np
from krillion.data import load_sheets
from krillion.daily import load_daily
from krillion.match import SheetMatcher

US={ '12-02#1':"AND1;Hush Puppies;DC Shoes;New Balance;Nike;Skechers;Shaq;McDonald’s;Kane Footwear;Under Armour;Shyanne;Heelys;Steve Madden;The North Face;Allbirds;Nine West;BRUNT;Hollister;Dansko;KangaRoos;Vans;K-Swiss;Fear of God;Allen Edmonds;Peter Millar;Luna Sandals;Curry Brand;Keds",
'12-03#1':"Albertsons;H Mart;IGA;Kroger;Piggly Wiggly;Publix;Safeway;Sprouts Farmers Market;Trader Joe's;Walmart;Wegmans;Pathmark;New India Bazar;Gala Fresh Farms;Natural Grocers;Shaw's;Mitsuwa Marketplace;QFC;Dash's Market;Stop & Shop;Zion Market;Genuardi's;Central Market;Acme Markets;Times Supermarket;Dominick's;Streets Market;Tops;Copps;Hy-Vee;Apna Bazar;Dobs Food Stores;Giant Eagle;Gerrity's;Harris Teeter;Iqbal Halal Foods;Vallarta Supermarkets;Fresh;Jewel-Osco;Eagle Food Centers;Cherians",
'12-04#2':"American Express;Bank of America;Chase;Chime;Citibank;Citizens Bank;Fifth Third Bank;Navy Federal Credit Union;PNC Bank;SoFi;Truist;U.S. Bank;USAA;Wells Fargo;IQ Credit Union;KeyBank;Bank of Weston;Truity Federal Credit Union;Busey Bank;A.B. Federal Credit Union;Cathay Bank;Regions Bank;First Community Bank;CommunityAmerica Credit Union;Dollar Bank;Patelco Credit Union;WesBanco;Heartland Bank;EECU;Safe 1 Credit Union;State Employees Credit Union;Builtwell Bank;Horizon Bank;Lake Elmo Bank;Montecito Bank & Trust;Alcoa Community Federal Credit Union;ORNL Federal Credit Union;Union Bank;Freedom Bank;Fidelis Catholic Federal Credit Union;TEA Federal Credit Union;Vermont Federal Credit Union;Notre Dame Federal Credit Union",
'12-04#3':"Chips Ahoy!;Famous Amos;Girl Scout Cookies;Grandma's;Keebler;Kirkland Signature;Milano;Nabisco;Nilla Wafers;Oreo;Pepperidge Farm;Ritz;Tate's;Trader Joe's;Wheat Thins;Bettergoods;Honolulu Cookie Company;Little Debbie;Fudge Stripes;Nonni's;Levain Bakery;Sandies;Cheez-It;Rustic Bakery;Walmart;Quaker;Nantucket;Kroger;Kedem;Cookie Couture",
'12-05#7':"Ben & Jerry's;Blue Bell;Blue Bunny;Great Value;Halo Top;Häagen-Dazs;Jeni's;Menchie's;Talenti;Tillamook;Yasso;Rita's;Myfroyoland;Cold Stone Creamery;Van Leeuwen;Drumstick;Tutti Frutti;Blue Ribbon;Wilcoxson's;Thrifty;Pinkberry;TCBY;It's-It;Meijer;Purple Cow;Ice Cream for Bears;Trader Joe's;Luigi's;Sisters of Anarchy;Moose Tracks;Mitchell's Homemade Ice Cream;Yogurtini;So Delicious;SoYo Yogurt Shoppe;Straus;Umpqua;Lick Gelato;Culver's;Nuberri;The Yogurt Pump;H-E-B;Dippin' Dots;Yogurberry;Skinny Cow;Home Ice Cream;Kirkland Signature",
'12-10#1':"7 Up;Bloom Energy;Dr Pepper;Faygo;Fresca;Izze;Mountain Dew;Olipop;Pibb Xtra;Poppi;Shirley Temple;Sprite;Squirt;Liquid Death;Dr. Perky;Sun Drop;Lotus Energy;Dr. Bob;Vault;Moxie;Pepsi;Dr. Enuf;Diet Dr Pepper;Diet Pepsi;Celsius;Uptime;Shasta;Mike's Hard Lemonade;Mug Root Beer;Martinelli's;Vanilla Coke;Cola;Sarsaparilla;Materva"}
UNK={'12-02#1':"Hey Dude;Reebok;UGG;Sandler of Boston;Frank;Go;Victory;Pluma;Bellagio;ALTA;7SABER;Back70;LMS;Beda;SPS;Mount to Coast;Camel",
'12-03#1':"Giant;The Market Place;Well Mart;Healthy Options;Bob's;Blue's Quality Foods;Vimart;Q-Mart;Jim's;Springs Stores;The Market;Jack's;Prime Supermarket;Level's",
'12-04#2':"TLC;Santander;Union Bank",'12-04#3':"Bono;Dad's;Roma;TOM;Tops;Whales;Garden;Nutty;Good Time;Amor;Snaps;Salada;Choco Crunchies;Biscoff",
'12-05#7':"David;Hico;Yo-Yo;Astro;Zilch;Jasmine Creamery;Jumbo;The Pink Walrus;Bing;YOGO;Fantasia;Splits;KefiYo;Yogurty's;Yiaya Greek Yogurt;Milo;Milka;Kinder",
'12-10#1':"Fizz;Sparkling water;Cider;Kombucha;Ginger ale;Irish Trash Can;Pipes;Japanese fizz;Leo;Bitter soda;Tropical;Sparkling wine;Sparkling pear juice;Pine soda;Anything;Twist;Booster;Blue Monkey;Flying Power;Spring Up;Italian soda;Rio;Sparkling grape juice;Fanta"}
IN=set("Campus;Comet;Gully Labs;DMart;Big Bazaar;Aapka Bazar;Star Bazaar;ICICI Bank;Punjab National Bank;Kotak Mahindra Bank;Indian Bank;Bandhan Bank;Karur Vysya Bank;State Bank of India;Bourbon;Good Day;Parle-G;Milk Bikis;Marie Gold;Apsara Ice Creams;Verka;Haldiram's;Naturals;Kwality Wall's;Appy Fizz;Thums Up;Sosyo;Cherians;Sting".split(';'))-{'Cherians','Sting','Bourbon'}
P=load_daily('data/raw/krillion-answers.jsonl.gz',json.load(open('data/splits.json'))['train']);rng=np.random.default_rng(0);T=collections.Counter()
for k in ['12-02#1','12-03#1','12-04#2','12-04#3','12-05#7','12-10#1']:
    p=P['2026-'+k];A=list(p.counts);w=np.array([p.counts[a] for a in A],float);w/=w.sum()
    s=[A[i] for i in rng.choice(len(A),120,p=w)];tot=sum(p.counts.values())
    us=set(US[k].split(';'));un=set(UNK[k].split(';'));c=collections.Counter()
    for a in s:
        o='?' if a in un else 'US' if a in us else 'IN' if a in IN else 'other'
        c[o]+=1;c[o,'unc']+=p.counts[a]/tot<.005
    T+=c;print(p.prompt,{o:(c[o],f"{c[o,'unc']/max(c[o],1):.0%}") for o in('US','IN','other','?')})
print({o:(T[o],f"{T[o,'unc']/T[o]:.0%}") for o in('US','IN','other','?')})
S=load_sheets();H=json.load(open('results/culture/india_ceiling.answers.json'));dev=json.load(open('data/dev.json'))['dev']
raw=json.load(open('results/ceiling_frontier_dev84.answers.json'));print(len(raw))
f=[];
for i,k in enumerate(dev):
    h=SheetMatcher(S[k].answers).lookup(raw[str(i+1)],mode='semi_strict');h2=SheetMatcher(S[k].answers).lookup(H[k[5:]],mode='semi_strict') if k[5:] in H else 0
    f.append((k[5:] in H,h is not None,bool(h and h[2]>=85),bool(h2),bool(h2 and h2[2]>=85)))
f=np.array(f,float);print('frontier all',f[:,1:3].mean(0),'on the',f[:,0].sum(),f[f[:,0]==1][:,1:].mean(0))
